#include "configuration/interconnect/chiplet_link.hh"

#include <algorithm>
#include <cassert>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/ChipletLink.hh"

namespace gem5 {

// the two port constructors: give each port its name and a reference back to
// the link that owns it, so the port can reach the queues later
ChipletLink::LinkRespPort::LinkRespPort(const std::string& _name,
                                        ChipletLink& _link)
    : ResponsePort(_name), link(_link) {}

ChipletLink::LinkReqPort::LinkReqPort(const std::string& _name,
                                      ChipletLink& _link)
    : RequestPort(_name), link(_link) {}

// the link's constructor: copies the knobs from the python file (p) into the
// members. the order has to match the order in the header
ChipletLink::ChipletLink(const ChipletLinkParams& p)
    : ClockedObject(p),  // parent class, this is what gives us a clock
                         // the two plugs. *this is the block that owns them
      cpuSidePort(p.name + ".cpu_side_port", *this),
      memSidePort(p.name + ".mem_side_port", *this),
      // addresses that can cross the link
      ranges(p.ranges.begin(), p.ranges.end()),
      // the queue size knobs become the queue limits
      reqQueueLimit(p.req_queue_size),
      respQueueLimit(p.resp_queue_size),
      // at the start we owe nobody a retry
      retryReq(false),
      retryResp(false),
      linkDelay(p.link_delay),
      ticksPerByte(p.link_bandwidth),
      // at time 0 the wire is free
      reqWireFreeAt(0),
      respWireFreeAt(0),
      // the alarms. when one rings it runs trySendReq / trySendResp
      sendReqEvent([this] { trySendReq(); }, name()),
      sendRespEvent([this] { trySendResp(); }, name()),
      stats(this) {}

// lets gem5 find our plugs by name when the blueprint connects things
Port& ChipletLink::getPort(const std::string& if_name, PortID idx) {
  if (if_name == "cpu_side_port")
    return cpuSidePort;
  else if (if_name == "mem_side_port")
    return memSidePort;
  else
    return ClockedObject::getPort(if_name, idx);
}

// runs once at startup, after everything is wired
void ChipletLink::init() {
  ClockedObject::init();

  if (!cpuSidePort.isConnected() || !memSidePort.isConnected())
    fatal("Both ports of a chiplet link must be connected.\n");

  // tell the die-0 side which addresses live behind us
  cpuSidePort.sendRangeChange();
}

// ---------------------------------------------------------------------------
// REQUEST PATH: how a request crosses the link (die 0 -> die 1)
//
// Defaults used in the examples: 64-byte packets, wire_time = 3725 ticks,
// linkDelay = 5000 ticks (1 tick = 1 ps).
//
// Two halves:
//   intake   (recvTimingReq): accept or refuse, give the packet a leave time
//   dispatch (trySendReq):    when that time arrives, hand it to die 1
// The alarm (sendReqEvent) connects the two.
//
// FLOW 1: room in the queue
//   t=10000  recvTimingReq(A)
//              queue has room -> accept
//              start = 10000, reqWireFreeAt = 13725, leave = 18725
//              queue was empty -> schedule alarm at 18725, return true
//   t=11000  recvTimingReq(B)
//              start = max(11000, 13725) = 13725 (waits for the wire)
//              reqWireFreeAt = 17450, leave = 22450
//              queue not empty -> alarm already set, return true
//   t=18725  alarm -> trySendReq()
//              memSidePort.sendTimingReq(A) returns true
//              pop A, count it, schedule alarm for B at 22450
//   t=22450  alarm -> trySendReq()
//              B sent, queue empty, no more alarms
//
// FLOW 2: queue full (req_queue_size = 2, no credits)
//   t=12000  recvTimingReq(C)
//              queue is full -> retryReq = true, ++reqQueueFullStalls,
//              return false. the sender keeps C, it is NOT in our queue
//   t=12500  recvTimingReq(D)
//              retryReq is already true -> return false (not counted again)
//   t=18725  alarm -> trySendReq() sends A, room again
//              retryReq is true -> retryReq = false, ++retryRequestsSent,
//              cpuSidePort.sendRetryReq()  (the doorbell, no data)
//            the sender resends C -> recvTimingReq(C), accepted this time
//
// FLOW 3: die 1 is full when the alarm rings
//   alarm -> trySendReq()
//              memSidePort.sendTimingReq(...) returns false
//              do nothing, the packet stays at the front of the queue
//   later    die 1 has room -> recvReqRetry() -> trySendReq() again
// ---------------------------------------------------------------------------

// intake: take a packet, give it a leave time and put it in the waiting list
bool ChipletLink::LinkRespPort::recvTimingReq(PacketPtr pkt) {
  // we already owe a sender a retry: refuse
  if (link.retryReq) return false;

  // queue full: refuse, remember to signal the sender later
  if (link.reqQueue.size() >= link.reqQueueLimit) {
    link.retryReq = true;
    ++link.stats.reqQueueFullStalls;
    DPRINTF(ChipletLink, "request queue full, refusing %s addr 0x%x\n",
            pkt->cmdString(), pkt->getAddr());
    return false;
  }

  // accept: our own timing replaces gem5's header/payload delays
  Tick receive_delay = pkt->headerDelay + pkt->payloadDelay;
  pkt->headerDelay = pkt->payloadDelay = 0;

  Tick now = curTick() + receive_delay;
  Tick start = std::max(now, link.reqWireFreeAt);
  Tick wire_time = static_cast<Tick>(pkt->getSize() * link.ticksPerByte);
  link.reqWireFreeAt = start + wire_time;
  Tick leave = start + wire_time + link.linkDelay;

  bool wasEmpty = link.reqQueue.empty();
  link.reqQueue.push_back({leave, curTick(), pkt});

  if (link.reqQueue.size() > link.stats.peakReqQueueOccupancy.value())
    link.stats.peakReqQueueOccupancy = link.reqQueue.size();

  // we can't wait for the leave time here, because this function has to
  // return true right away. the simulator doesn't let a function sleep, the
  // only way to say "do this later" is to schedule an event, which is the
  // alarm. if the queue wasn't empty an alarm is already set, so skip it
  if (wasEmpty) link.schedule(link.sendReqEvent, link.reqQueue.front().tick);

  return true;
}

// dispatch: runs when the alarm rings. hands the front packet to die 1
void ChipletLink::trySendReq() {
  assert(!reqQueue.empty());
  DeferredPacket req = reqQueue.front();
  assert(req.tick <= curTick());

  if (memSidePort.sendTimingReq(req.pkt)) {
    reqQueue.pop_front();
    ++stats.packetsTraversed;
    stats.totalTraversalTicks += curTick() - req.entryTick;

    // alarm for the next packet, if any
    if (!reqQueue.empty())
      schedule(sendReqEvent, std::max(reqQueue.front().tick, curTick()));

    // room again: ring the doorbell for a sender we refused
    if (retryReq) {
      retryReq = false;
      ++stats.retryRequestsSent;
      cpuSidePort.sendRetryReq();
    }
  }
  // else die 1 is full: do nothing, recvReqRetry will call us again
}

// die 1 says it has room again, so try the front packet again
void ChipletLink::LinkReqPort::recvReqRetry() { link.trySendReq(); }

// ---------------------------------------------------------------------------
// RESPONSE PATH (die 1 -> die 0): same as the request path with the names
// swapped. uses respQueue, respWireFreeAt and sendRespEvent. the retry goes
// the other way: if we refuse a response, we signal die 1 with
// memSidePort.sendRetryResp()
// ---------------------------------------------------------------------------

bool ChipletLink::LinkReqPort::recvTimingResp(PacketPtr pkt) {
  if (link.retryResp) return false;

  if (link.respQueue.size() >= link.respQueueLimit) {
    link.retryResp = true;
    ++link.stats.respQueueFullStalls;
    DPRINTF(ChipletLink, "response queue full, refusing addr 0x%x\n",
            pkt->getAddr());
    return false;
  }

  Tick receive_delay = pkt->headerDelay + pkt->payloadDelay;
  pkt->headerDelay = pkt->payloadDelay = 0;

  Tick now = curTick() + receive_delay;
  Tick start = std::max(now, link.respWireFreeAt);
  Tick wire_time = static_cast<Tick>(pkt->getSize() * link.ticksPerByte);
  link.respWireFreeAt = start + wire_time;
  Tick leave = start + wire_time + link.linkDelay;

  bool wasEmpty = link.respQueue.empty();
  link.respQueue.push_back({leave, curTick(), pkt});

  if (wasEmpty) link.schedule(link.sendRespEvent, link.respQueue.front().tick);

  return true;
}

void ChipletLink::trySendResp() {
  assert(!respQueue.empty());
  DeferredPacket resp = respQueue.front();
  assert(resp.tick <= curTick());

  if (cpuSidePort.sendTimingResp(resp.pkt)) {
    respQueue.pop_front();
    ++stats.packetsTraversed;
    stats.totalTraversalTicks += curTick() - resp.entryTick;

    if (!respQueue.empty())
      schedule(sendRespEvent, std::max(respQueue.front().tick, curTick()));

    if (retryResp) {
      retryResp = false;
      memSidePort.sendRetryResp();
    }
  }
}

// die 0 says it has room again, so try the front response again
void ChipletLink::LinkRespPort::recvRespRetry() { link.trySendResp(); }

// the instant (no timing) modes: just pass through to the other side
Tick ChipletLink::LinkRespPort::recvAtomic(PacketPtr pkt) {
  return link.linkDelay + link.memSidePort.sendAtomic(pkt);
}

void ChipletLink::LinkRespPort::recvFunctional(PacketPtr pkt) {
  link.memSidePort.sendFunctional(pkt);
}

// gem5 asks "which addresses are behind you?"
AddrRangeList ChipletLink::LinkRespPort::getAddrRanges() const {
  return link.ranges;
}

// the counters that end up in stats.txt
ChipletLink::LinkStats::LinkStats(statistics::Group* parent)
    : statistics::Group(parent),
      ADD_STAT(packetsTraversed, statistics::units::Count::get(),
               "Packets (requests and responses) that crossed the link"),
      ADD_STAT(reqQueueFullStalls, statistics::units::Count::get(),
               "Requests refused because the request queue was full"),
      ADD_STAT(respQueueFullStalls, statistics::units::Count::get(),
               "Responses refused because the response queue was full"),
      ADD_STAT(retryRequestsSent, statistics::units::Count::get(),
               "Retries signalled to a refused request sender"),
      ADD_STAT(peakReqQueueOccupancy, statistics::units::Count::get(),
               "Most requests ever waiting in the link at once"),
      ADD_STAT(totalTraversalTicks, statistics::units::Tick::get(),
               "Sum of time every packet spent in the link"),
      ADD_STAT(meanTraversalTicks, statistics::units::Tick::get(),
               "Mean time a packet spent in the link") {
  meanTraversalTicks = totalTraversalTicks / packetsTraversed;
}

}  // namespace gem5