#ifndef __CONFIGURATION_INTERCONNECT_CHIPLET_LINK_HH__
#define __CONFIGURATION_INTERCONNECT_CHIPLET_LINK_HH__

#include <deque>

#include "base/statistics.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/ChipletLink.hh"
#include "sim/clocked_object.hh"

namespace gem5 {

class ChipletLink : public ClockedObject {
 private:
  class LinkRespPort : public ResponsePort  // faces die 0
  {
   private:
    ChipletLink& link;

   public:
    LinkRespPort(const std::string& name, ChipletLink& link);

   protected:
    bool recvTimingReq(PacketPtr pkt) override;
    void recvRespRetry() override;
    Tick recvAtomic(PacketPtr pkt) override;
    void recvFunctional(PacketPtr pkt) override;
    AddrRangeList getAddrRanges() const override;
  };

  class LinkReqPort : public RequestPort  // faces die 1
  {
   private:
    ChipletLink& link;

   public:
    LinkReqPort(const std::string& name, ChipletLink& link);

   protected:
    bool recvTimingResp(PacketPtr pkt) override;
    void recvReqRetry() override;
  };

  LinkRespPort cpuSidePort;
  LinkReqPort memSidePort;
  const AddrRangeList ranges;  // the range of addresses that cross the link

  // A packet waiting in a queue, plus the earliest time it may leave
  struct DeferredPacket {
    Tick tick;       // earliest time it may leave
    Tick entryTick;  // when it entered the link (for traversal time)
    PacketPtr pkt;
  };

  std::deque<DeferredPacket> reqQueue;   // requests heading to die 1
  std::deque<DeferredPacket> respQueue;  // responses heading to die 0

  const unsigned reqQueueLimit;   // max requests that can wait
  const unsigned respQueueLimit;  // max responses that can wait

  bool retryReq;   // we refused a request from die 0, owe it a retry
  bool retryResp;  // we refused a response from die 1, owe it a retry

  const Tick linkDelay;       // fixed crossing time, from link_delay
  const double ticksPerByte;  // time to put 1 byte on the wire

  Tick reqWireFreeAt;   // when the request wire is next free
  Tick respWireFreeAt;  // when the response wire is next free

  EventFunctionWrapper sendReqEvent;   // alarm: front request may leave
  EventFunctionWrapper sendRespEvent;  // alarm: front response may leave

  void trySendReq();   // send the front request if it's time
  void trySendResp();  // send the front response if it's time

  struct LinkStats : public statistics::Group {
    LinkStats(statistics::Group* parent);

    statistics::Scalar packetsTraversed;
    statistics::Scalar reqQueueFullStalls;
    statistics::Scalar respQueueFullStalls;
    statistics::Scalar retryRequestsSent;
    statistics::Scalar peakReqQueueOccupancy;
    statistics::Scalar totalTraversalTicks;
    statistics::Formula meanTraversalTicks;
  } stats;

 public:
  ChipletLink(const ChipletLinkParams& p);
  void init() override;

  Port& getPort(const std::string& if_name,
                PortID idx = InvalidPortID) override;

  unsigned reqQueueOccupancy() const {
    return static_cast<unsigned>(reqQueue.size());
  }
  unsigned reqQueueCapacity() const { return reqQueueLimit; }
  double reqQueueOccupancyRatio() const {
    return reqQueueLimit ? static_cast<double>(reqQueue.size()) / reqQueueLimit
                         : 0.0;
  }
};

}  // namespace gem5

#endif
