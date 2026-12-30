/*
 * Copyright (c) 2026 Hugh Wang
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer; redistributions in binary
 * form must reproduce the above copyright notice, this list of conditions and
 * the following disclaimer in the documentation and/or other materials
 * provided with the distribution; neither the name of the copyright holders
 * nor the names of its contributors may be used to endorse or promote products
 * derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "configuration/configurationA/slm_initiator.hh"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

#include "base/cprintf.hh"
#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/SlmInitiator.hh"
#include "mem/packet.hh"
#include "sim/core.hh"
#include "sim/sim_exit.hh"

namespace gem5
{

namespace
{

struct LatencyPercentiles
{
    Tick p50 = 0;
    Tick p95 = 0;
    Tick p99 = 0;
};

LatencyPercentiles
computePercentiles(std::vector<Tick> &samples)
{
    if (samples.empty())
        return {};
    std::sort(samples.begin(), samples.end());
    const auto count = samples.size();
    return {samples[count - count / 2 - 1],
            samples[count - count / 20 - 1],
            samples[count - count / 100 - 1]};
}

} // anonymous namespace

SlmInitiator::SlmInitiatorStats::SlmInitiatorStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(attempts, statistics::units::Count::get(), "Send attempts"),
      ADD_STAT(accepted, statistics::units::Count::get(), "Accepted requests"),
      ADD_STAT(completed, statistics::units::Count::get(), "Completed responses"),
      ADD_STAT(rejected, statistics::units::Count::get(), "Rejected send attempts"),
      ADD_STAT(retryCallbacks, statistics::units::Count::get(), "Retry callbacks"),
      ADD_STAT(peakOutstanding, statistics::units::Count::get(), "Peak in-flight requests"),
      ADD_STAT(initAccepted, statistics::units::Count::get(), "Initialization writes accepted"),
      ADD_STAT(initCompleted, statistics::units::Count::get(), "Initialization writes completed"),
      ADD_STAT(verifyAccepted, statistics::units::Count::get(), "Verification reads accepted"),
      ADD_STAT(verifyCompleted, statistics::units::Count::get(), "Verification reads completed"),
      ADD_STAT(workReadsAccepted, statistics::units::Count::get(), "Workload reads accepted"),
      ADD_STAT(workReadsCompleted, statistics::units::Count::get(), "Workload reads completed"),
      ADD_STAT(workWritesAccepted, statistics::units::Count::get(), "Workload writes accepted"),
      ADD_STAT(workWritesCompleted, statistics::units::Count::get(), "Workload writes completed"),
      ADD_STAT(payloadBytesRead, statistics::units::Byte::get(), "Workload bytes read"),
      ADD_STAT(payloadBytesWritten, statistics::units::Byte::get(), "Workload bytes written"),
      ADD_STAT(workReadLatency, statistics::units::Tick::get(), "Workload read response latency"),
      ADD_STAT(workWriteLatency, statistics::units::Tick::get(), "Workload write response latency"),
      ADD_STAT(maxWorkReadLatency, statistics::units::Tick::get(), "Maximum workload read latency"),
      ADD_STAT(maxWorkWriteLatency, statistics::units::Tick::get(), "Maximum workload write latency"),
      ADD_STAT(p50WorkReadLatency, statistics::units::Tick::get(), "p50 workload read latency"),
      ADD_STAT(p95WorkReadLatency, statistics::units::Tick::get(), "p95 workload read latency"),
      ADD_STAT(p99WorkReadLatency, statistics::units::Tick::get(), "p99 workload read latency"),
      ADD_STAT(p50WorkWriteLatency, statistics::units::Tick::get(), "p50 workload write latency"),
      ADD_STAT(p95WorkWriteLatency, statistics::units::Tick::get(), "p95 workload write latency"),
      ADD_STAT(p99WorkWriteLatency, statistics::units::Tick::get(), "p99 workload write latency"),
      ADD_STAT(measuredTicks, statistics::units::Tick::get(), "Measured workload interval"),
      ADD_STAT(opsCompleted, statistics::units::Count::get(), "SLM operators completed"),
      ADD_STAT(verificationErrors, statistics::units::Count::get(), "Readback mismatches")
{}

SlmInitiator::SlmInitiator(const SlmInitiatorParams &p)
    : ClockedObject(p),
      stats(this),
      system(p.system),
      requestorId(system->getRequestorId(this)),
      port(name() + ".port", *this),
      driveEvent([this] { drive(); }, name() + ".drive"),
      computeEvent([this] { beginWrites(); }, name() + ".compute"),
      idleEvent([this] {
          phase = Phase::OpReadBurst;
          opReadIssued = opReadCompleted = 0;
          scheduleDrive(curTick());
      }, name() + ".idle"),
      timeoutEvent([this] { watchdogExpired(); }, name() + ".timeout",
                   false, Event::Progress_Event_Pri),
      schedulePath(p.schedule_path),
      weightBase(p.weight_base),
      weightWindowSize(p.weight_window_size),
      actBase(p.act_base),
      actWindowSize(p.act_window_size),
      kvBase(p.kv_base),
      kvWindowSize(p.kv_window_size),
      outputBase(p.output_base),
      outputWindowSize(p.output_window_size),
      defaultRequestSize(p.request_size),
      cacheLineSize(p.cache_line_size),
      defaultMaxOutstanding(p.max_outstanding),
      defaultRequestSpacing(p.request_spacing),
      payloadSeed(p.payload_seed),
      verifyMode(p.verify_mode),
      sampleVerifyCount(p.sample_verify_count),
      timeout(p.timeout),
      summaryPath(p.summary_path),
      backend(p.backend),
      connection(p.connection),
      memorySettings(p.memory_settings),
      crossbarSettings(p.crossbar_settings),
      modelName(p.model_name),
      phaseMode(p.phase_mode),
      coordinator(p.coordinator)
{
    loadSchedule();
    validateParameters();

    const uint64_t weightCap = weightWindowSize / defaultRequestSize;
    const uint64_t actCap = actWindowSize / defaultRequestSize;
    const uint64_t kvCap = kvWindowSize / defaultRequestSize;

    if (verifyMode == "none") {
        initWeightSlots = initActSlots = initKvSlots = 0;
        initTotalSlots = 0;
    } else if (verifyMode == "sampled") {
        initWeightSlots = std::min<uint64_t>(sampleVerifyCount, weightCap);
        initActSlots = std::min<uint64_t>(sampleVerifyCount, actCap);
        initKvSlots = std::min<uint64_t>(sampleVerifyCount, kvCap);
        initTotalSlots = initWeightSlots + initActSlots + initKvSlots;
    } else {
        initWeightSlots = weightCap;
        initActSlots = actCap;
        initKvSlots = kvCap;
        initTotalSlots = initWeightSlots + initActSlots + initKvSlots;
    }
}

void
SlmInitiator::loadSchedule()
{
    panic_if(schedulePath.empty(), "%s requires a non-empty schedule_path", name());
    std::ifstream in(schedulePath);
    panic_if(!in.is_open(), "%s could not open schedule_path %s", name(), schedulePath);

    const Tick ticksPerNs = std::max<Tick>(1, sim_clock::Frequency / 1000000000ULL);
    std::string line;
    bool firstLine = true;
    while (std::getline(in, line)) {
        if (line.empty())
            continue;
        if (firstLine) {
            firstLine = false;
            if (line.rfind("op_id", 0) == 0)
                continue;
        }
        std::istringstream ss(line);
        OpSpec op{};
        uint64_t computeNs = 0;
        uint64_t spacingNs = 0;
        uint64_t idleNs = 0;
        unsigned resetFlags = 0;
        panic_if(!(ss >> op.opId >> op.phase >> op.layer >> op.step >> op.opName
                      >> op.weightReads >> op.actReads >> op.kvReads
                      >> op.outputWrites >> op.kvWrites >> computeNs
                      >> op.requestSize >> op.stride >> op.maxOutstanding
                      >> spacingNs),
                 "%s malformed schedule row: %s", name(), line);
        if (!(ss >> idleNs))
            idleNs = 0;
        if (!(ss >> resetFlags))
            resetFlags = 0;
        op.computeDelay = computeNs * ticksPerNs;
        op.requestSpacing = std::max<Tick>(1, spacingNs * ticksPerNs);
        op.idleGap = idleNs * ticksPerNs;
        op.resetFlags = resetFlags;
        ops.push_back(op);
    }
    panic_if(ops.empty(), "%s loaded empty schedule from %s", name(), schedulePath);
}

void
SlmInitiator::validateParameters() const
{
    panic_if(defaultRequestSize == 0 || defaultRequestSize > cacheLineSize ||
             cacheLineSize == 0 || cacheLineSize % defaultRequestSize != 0,
             "request_size must be a nonzero divisor of cache_line_size");
    panic_if(defaultMaxOutstanding == 0 || defaultRequestSpacing == 0 || timeout == 0,
             "max_outstanding, request_spacing, and timeout must be positive");
    panic_if(verifyMode != "sampled" && verifyMode != "none" && verifyMode != "final",
             "verify_mode must be sampled, none, or final");

    struct Region { Addr base; unsigned size; const char *label; };
    const Region regions[] = {
        {weightBase, weightWindowSize, "weight"},
        {actBase, actWindowSize, "act"},
        {kvBase, kvWindowSize, "kv"},
        {outputBase, outputWindowSize, "output"},
    };
    for (size_t i = 0; i < 4; ++i) {
        panic_if(regions[i].size < cacheLineSize ||
                 regions[i].base % cacheLineSize != 0 ||
                 regions[i].size % cacheLineSize != 0,
                 "%s window must be cache-line aligned and non-empty",
                 regions[i].label);
        const Addr end_i = regions[i].base + regions[i].size;
        for (size_t j = 0; j < i; ++j) {
            const Addr end_j = regions[j].base + regions[j].size;
            panic_if(regions[i].base < end_j && regions[j].base < end_i,
                     "SLM windows %s and %s must not overlap",
                     regions[i].label, regions[j].label);
        }
    }

    for (const auto &op : ops) {
        panic_if(op.requestSize == 0 || op.requestSize > cacheLineSize ||
                 cacheLineSize % op.requestSize != 0,
                 "SLM op %llu request_size invalid", op.opId);
        panic_if(op.stride < op.requestSize,
                 "SLM op %llu stride must cover request_size", op.opId);
        panic_if(op.maxOutstanding == 0,
                 "SLM op %llu max_outstanding must be positive", op.opId);
        panic_if(op.totalReads() == 0 || op.totalWrites() == 0,
                 "SLM op %llu must have positive read and write counts", op.opId);
    }
}

Port &
SlmInitiator::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "port") {
        panic_if(idx != InvalidPortID, "SlmInitiator port is not a vector");
        return port;
    }
    return ClockedObject::getPort(if_name, idx);
}

void
SlmInitiator::init()
{
    ClockedObject::init();
    panic_if(!system->isTimingMode(), "%s requires timing memory mode", name());
    panic_if(!port.isConnected(), "%s.port is not connected", name());
}

void
SlmInitiator::startup()
{
    if (initTotalSlots == 0) {
        phase = Phase::OpReadBurst;
        currentOpIndex = 0;
        opReadIssued = opReadCompleted = 0;
    } else {
        phase = Phase::Initialize;
    }
    scheduleDrive(curTick());
}

bool
SlmInitiator::InitiatorPort::recvTimingResp(PacketPtr pkt)
{
    return owner.recvTimingResp(pkt);
}

void
SlmInitiator::InitiatorPort::recvReqRetry()
{
    owner.recvReqRetry();
}

void
SlmInitiator::InitiatorPort::recvRangeChange()
{
    owner.recvRangeChange();
}

unsigned
SlmInitiator::activeMaxOutstanding() const
{
    if (phase == Phase::OpReadBurst || phase == Phase::OpWriteBurst) {
        return ops[currentOpIndex].maxOutstanding;
    }
    return defaultMaxOutstanding;
}

Tick
SlmInitiator::activeRequestSpacing() const
{
    if (phase == Phase::OpReadBurst || phase == Phase::OpWriteBurst) {
        return ops[currentOpIndex].requestSpacing;
    }
    return defaultRequestSpacing;
}

void
SlmInitiator::scheduleDrive(Tick when)
{
    if (finished)
        return;
    if (!driveEvent.scheduled()) {
        schedule(driveEvent, when);
    } else if (when < driveEvent.when()) {
        reschedule(driveEvent, when, true);
    }
}

void
SlmInitiator::drive()
{
    if (finished || outstanding.size() >= activeMaxOutstanding())
        return;

    if (pendingPacket != nullptr && requestBlocked)
        return;

    if (pendingPacket == nullptr && !makePending())
        return;

    if (curTick() < nextSendTick) {
        scheduleDrive(nextSendTick);
        return;
    }

    ++attempts;
    ++stats.attempts;
    if (!port.sendTimingReq(pendingPacket)) {
        requestBlocked = true;
        updateWatchdog(false);
        ++rejected;
        ++stats.rejected;
        DPRINTF(SlmInitiator, "%s rejected %s op=%zu idx=%llu\n",
                name(), phaseName(), pendingTransaction.opIndex,
                pendingTransaction.index);
        return;
    }

    acceptPending();
    if (outstanding.size() < activeMaxOutstanding())
        scheduleDrive(nextSendTick);
}

Addr
SlmInitiator::initAddr(uint64_t idx) const
{
    if (idx < initWeightSlots)
        return weightBase + idx * defaultRequestSize;
    idx -= initWeightSlots;
    if (idx < initActSlots)
        return actBase + idx * defaultRequestSize;
    idx -= initActSlots;
    return kvBase + idx * defaultRequestSize;
}

Addr
SlmInitiator::opReadAddr(const OpSpec &op, uint64_t idx, bool &check) const
{
    check = false;
    if (idx < op.weightReads) {
        const uint64_t slot = (weightCursor * op.stride) % weightWindowSize;
        const Addr addr = weightBase + (slot / op.requestSize) * op.requestSize;
        check = (verifyMode == "final") ||
                (verifyMode == "sampled" &&
                 addr < weightBase + initWeightSlots * defaultRequestSize);
        return addr;
    }
    idx -= op.weightReads;
    if (idx < op.actReads) {
        const uint64_t slot = (actCursor * op.stride) % actWindowSize;
        const Addr addr = actBase + (slot / op.requestSize) * op.requestSize;
        check = (verifyMode == "final") ||
                (verifyMode == "sampled" &&
                 addr < actBase + initActSlots * defaultRequestSize);
        return addr;
    }
    const uint64_t slot = (kvReadCursor * op.stride) % kvWindowSize;
    const Addr addr = kvBase + (slot / op.requestSize) * op.requestSize;
    // KV-cache is dynamically written during prefill/decode; skip static init check.
    check = false;
    return addr;
}

Addr
SlmInitiator::opWriteAddr(const OpSpec &op, uint64_t idx) const
{
    if (idx < op.outputWrites) {
        const uint64_t slot = (outputCursor * op.stride) % outputWindowSize;
        return outputBase + (slot / op.requestSize) * op.requestSize;
    }
    const uint64_t slot = (kvWriteCursor * op.stride) % kvWindowSize;
    return kvBase + (slot / op.requestSize) * op.requestSize;
}

bool
SlmInitiator::makePending()
{
    Transaction tx{};
    Addr addr = 0;
    unsigned reqSize = defaultRequestSize;
    bool write = false;

    switch (phase) {
      case Phase::Initialize:
        if (initIssued == initTotalSlots)
            return false;
        tx = {Kind::InitWrite, 0, initIssued, defaultRequestSize, false, 0};
        addr = initAddr(initIssued);
        write = true;
        break;

      case Phase::OpReadBurst: {
        const OpSpec &op = ops[currentOpIndex];
        if (opReadIssued == 0 && opReadCompleted == 0 && pendingPacket == nullptr) {
            if (op.resetFlags & 0x1u) weightCursor = 0;
            if (op.resetFlags & 0x2u) actCursor = 0;
            if (op.resetFlags & 0x4u) kvReadCursor = 0;
            if (op.resetFlags & 0x8u) outputCursor = 0;
        }
        if (opReadIssued == op.totalReads()) {
            phase = Phase::OpWaitReads;
            return false;
        }
        bool check = false;
        addr = opReadAddr(op, opReadIssued, check);
        reqSize = op.requestSize;
        tx = {Kind::WorkRead, currentOpIndex, opReadIssued, reqSize, check, 0};
        break;
      }

      case Phase::OpWriteBurst: {
        const OpSpec &op = ops[currentOpIndex];
        if (opWriteIssued == op.totalWrites()) {
            phase = Phase::OpWaitWrites;
            return false;
        }
        addr = opWriteAddr(op, opWriteIssued);
        reqSize = op.requestSize;
        tx = {Kind::WorkWrite, currentOpIndex, opWriteIssued, reqSize, false, 0};
        write = true;
        break;
      }

      case Phase::Verify:
        if (verifyIssued == verifyTotalSlots)
            return false;
        addr = outputBase + verifyIssued * defaultRequestSize;
        tx = {Kind::VerifyRead, 0, verifyIssued, defaultRequestSize, true, 0};
        break;

      default:
        return false;
    }

    pendingTransaction = tx;
    pendingPacket = makePacket(addr, reqSize, write, tx.kind);
    return true;
}

void
SlmInitiator::acceptPending()
{
    const bool firstOutstanding = outstanding.empty();
    requestBlocked = false;
    pendingTransaction.accepted = curTick();
    outstanding.emplace(pendingPacket, pendingTransaction);
    updateWatchdog(firstOutstanding);
    ++accepted;
    ++stats.accepted;
    peakOutstanding = std::max<uint64_t>(peakOutstanding, outstanding.size());
    stats.peakOutstanding = peakOutstanding;

    switch (pendingTransaction.kind) {
      case Kind::InitWrite:
        ++initIssued;
        ++stats.initAccepted;
        break;

      case Kind::WorkRead: {
        const OpSpec &op = ops[pendingTransaction.opIndex];
        if (opReadIssued == 0) {
            opStartTick = curTick();
            if (!measurementStarted) {
                measuredStart = curTick();
                measurementStarted = true;
            }
        }
        if (opReadIssued < op.weightReads)
            ++weightCursor;
        else if (opReadIssued < op.weightReads + op.actReads)
            ++actCursor;
        else
            ++kvReadCursor;
        ++opReadIssued;
        ++totalWorkReadsAccepted;
        ++stats.workReadsAccepted;
        break;
      }

      case Kind::WorkWrite: {
        const OpSpec &op = ops[pendingTransaction.opIndex];
        if (opWriteIssued < op.outputWrites) {
            ++outputCursor;
            const uint64_t maxSlots = outputWindowSize / defaultRequestSize;
            if (outputSlotsWritten < maxSlots)
                ++outputSlotsWritten;
        } else {
            ++kvWriteCursor;
        }
        ++opWriteIssued;
        ++totalWorkWritesAccepted;
        ++stats.workWritesAccepted;
        totalBytesWritten += pendingTransaction.reqSize;
        stats.payloadBytesWritten += pendingTransaction.reqSize;
        break;
      }

      case Kind::VerifyRead:
        ++verifyIssued;
        ++stats.verifyAccepted;
        break;
    }

    nextSendTick = curTick() + activeRequestSpacing();
    pendingPacket = nullptr;
}

bool
SlmInitiator::recvTimingResp(PacketPtr pkt)
{
    const auto found = outstanding.find(pkt);
    if (found == outstanding.end())
        panic("%s received an unmatched response at %#x", name(), pkt->getAddr());

    const Transaction tx = found->second;
    outstanding.erase(found);
    ++completed;
    ++stats.completed;
    updateWatchdog(true);
    responseComplete(tx, pkt);
    delete pkt;
    return true;
}

void
SlmInitiator::recvReqRetry()
{
    ++retries;
    ++stats.retryCallbacks;
    if (phase == Phase::OpReadBurst || phase == Phase::OpWriteBurst) {
        const OpSpec &op = ops[currentOpIndex];
        ++phaseBreakdown[op.phase].retries;
        ++opBreakdown[op.opName].retries;
    }
    panic_if(pendingPacket == nullptr,
             "%s got recvReqRetry without a retained packet", name());
    requestBlocked = false;
    scheduleDrive(std::max(curTick(), nextSendTick));
}

void
SlmInitiator::updateWatchdog(bool madeProgress)
{
    const bool armed = timeoutEvent.scheduled();
    if (outstanding.empty() && !requestBlocked) {
        if (armed)
            deschedule(timeoutEvent);
        return;
    }
    if (madeProgress || !armed)
        lastProgressTick = curTick();
    if (!armed)
        schedule(timeoutEvent, curTick() + timeout);
}

void
SlmInitiator::watchdogExpired()
{
    const Tick elapsed = curTick() - lastProgressTick;
    if (elapsed < timeout) {
        schedule(timeoutEvent, curTick() + (timeout - elapsed));
        return;
    }
    finish(csprintf("%s request-progress timeout after %llu ticks "
                    "(phase=%s, op=%zu/%zu, outstanding=%llu, waiting=%s)",
                    name(), elapsed, phaseName(), currentOpIndex, ops.size(),
                    outstanding.size(), requestBlocked ? "yes" : "no"), 1);
}

void
SlmInitiator::recvRangeChange()
{
    rangesChanged = true;
}

void
SlmInitiator::responseComplete(const Transaction &tx, PacketPtr pkt)
{
    const Tick latency = curTick() - tx.accepted;
    switch (tx.kind) {
      case Kind::InitWrite:
        ++initCompletedCount;
        ++stats.initCompleted;
        if (initCompletedCount == initTotalSlots) {
            phase = Phase::OpReadBurst;
            currentOpIndex = 0;
            opReadIssued = opReadCompleted = 0;
        }
        scheduleDrive(curTick());
        break;

      case Kind::WorkRead: {
        if (tx.checkReadback) {
            for (unsigned offset = 0; offset < tx.reqSize; ++offset) {
                if (pkt->getConstPtr<uint8_t>()[offset] !=
                    inputByte(pkt->getAddr(), offset)) {
                    ++verificationErrors;
                    ++stats.verificationErrors;
                    finish("input readback mismatch", 1);
                    return;
                }
            }
        }
        const OpSpec &op = ops[tx.opIndex];
        ++opReadCompleted;
        ++totalWorkReadsCompleted;
        ++stats.workReadsCompleted;
        totalBytesRead += tx.reqSize;
        stats.payloadBytesRead += tx.reqSize;
        workReadLatencySum += latency;
        workReadLatencySamples.push_back(latency);
        stats.workReadLatency += latency;
        maxWorkReadLatency = std::max(maxWorkReadLatency, latency);
        stats.maxWorkReadLatency = maxWorkReadLatency;

        auto &pAcc = phaseBreakdown[op.phase];
        ++pAcc.readsCompleted;
        pAcc.bytesRead += tx.reqSize;
        pAcc.readLatencySum += latency;
        pAcc.maxReadLatency = std::max(pAcc.maxReadLatency, latency);
        pAcc.readLatencySamples.push_back(latency);

        auto &oAcc = opBreakdown[op.opName];
        ++oAcc.readsCompleted;
        oAcc.bytesRead += tx.reqSize;
        oAcc.readLatencySum += latency;
        oAcc.maxReadLatency = std::max(oAcc.maxReadLatency, latency);
        oAcc.readLatencySamples.push_back(latency);

        if (opReadCompleted == op.totalReads() && opReadIssued == op.totalReads())
            beginCompute();
        else
            scheduleDrive(curTick());
        break;
      }

      case Kind::WorkWrite: {
        const OpSpec &op = ops[tx.opIndex];
        ++opWriteCompleted;
        ++totalWorkWritesCompleted;
        ++stats.workWritesCompleted;
        workWriteLatencySum += latency;
        workWriteLatencySamples.push_back(latency);
        stats.workWriteLatency += latency;
        maxWorkWriteLatency = std::max(maxWorkWriteLatency, latency);
        stats.maxWorkWriteLatency = maxWorkWriteLatency;

        auto &pAcc = phaseBreakdown[op.phase];
        ++pAcc.writesCompleted;
        pAcc.bytesWritten += tx.reqSize;
        pAcc.writeLatencySum += latency;
        pAcc.maxWriteLatency = std::max(pAcc.maxWriteLatency, latency);
        pAcc.writeLatencySamples.push_back(latency);

        auto &oAcc = opBreakdown[op.opName];
        ++oAcc.writesCompleted;
        oAcc.bytesWritten += tx.reqSize;
        oAcc.writeLatencySum += latency;
        oAcc.maxWriteLatency = std::max(oAcc.maxWriteLatency, latency);
        oAcc.writeLatencySamples.push_back(latency);

        if (opWriteCompleted == op.totalWrites() && opWriteIssued == op.totalWrites())
            finishOp();
        else
            scheduleDrive(curTick());
        break;
      }

      case Kind::VerifyRead:
        for (unsigned offset = 0; offset < tx.reqSize; ++offset) {
            if (pkt->getConstPtr<uint8_t>()[offset] !=
                outputByte(pkt->getAddr(), offset)) {
                ++verificationErrors;
                ++stats.verificationErrors;
                finish("output verification mismatch", 1);
                return;
            }
        }
        ++verifyCompletedCount;
        ++stats.verifyCompleted;
        if (verifyCompletedCount == verifyTotalSlots) {
            panic_if(!outstanding.empty() || pendingPacket != nullptr,
                     "%s completed with requests still retained", name());
            finish("DSP prototype completed", 0);
        } else {
            scheduleDrive(curTick());
        }
        break;
    }
}

void
SlmInitiator::beginCompute()
{
    if (finished || (phase != Phase::OpReadBurst && phase != Phase::OpWaitReads))
        return;
    phase = Phase::OpCompute;
    const Tick delay = ops[currentOpIndex].computeDelay;
    schedule(computeEvent, curTick() + delay);
}

void
SlmInitiator::beginWrites()
{
    if (finished)
        return;
    phase = Phase::OpWriteBurst;
    opWriteIssued = opWriteCompleted = 0;
    scheduleDrive(curTick());
}

void
SlmInitiator::finishOp()
{
    measuredEnd = curTick();
    const Tick opTicks = curTick() - opStartTick;
    opTimes.push_back(opTicks);
    const OpSpec &op = ops[currentOpIndex];
    ++phaseBreakdown[op.phase].opsCompleted;
    phaseBreakdown[op.phase].elapsedTicks += opTicks;
    ++opBreakdown[op.opName].opsCompleted;
    opBreakdown[op.opName].elapsedTicks += opTicks;
    ++stats.opsCompleted;

    const Tick idleGap = op.idleGap;
    ++currentOpIndex;
    if (currentOpIndex == ops.size()) {
        beginVerify();
        return;
    }
    if (idleGap > 0) {
        phase = Phase::OpIdle;
        schedule(idleEvent, curTick() + idleGap);
        return;
    }
    phase = Phase::OpReadBurst;
    opReadIssued = opReadCompleted = 0;
    scheduleDrive(curTick());
}

void
SlmInitiator::beginVerify()
{
    if (measurementStarted) {
        stats.measuredTicks = measuredEnd - measuredStart;
    }
    if (verifyMode == "none" || outputSlotsWritten == 0) {
        verifyTotalSlots = 0;
        finish("DSP prototype completed", 0);
        return;
    }
    verifyTotalSlots = (verifyMode == "sampled")
        ? std::min<uint64_t>(sampleVerifyCount, outputSlotsWritten)
        : outputSlotsWritten;
    phase = Phase::Verify;
    verifyIssued = verifyCompletedCount = 0;
    scheduleDrive(curTick());
}

void
SlmInitiator::finish(const std::string &reason, int exit_code)
{
    if (finished)
        return;
    finished = true;
    phase = Phase::Done;
    if (timeoutEvent.scheduled())
        deschedule(timeoutEvent);
    writeSummary(reason);
    if (coordinator)
        coordinator->agentFinished(reason, exit_code);
    else
        exitSimLoop(reason, exit_code);
}

PacketPtr
SlmInitiator::makePacket(Addr addr, unsigned size, bool write, Kind kind)
{
    auto request = std::make_shared<Request>(addr, size, 0, requestorId);
    PacketPtr packet = new Packet(request, write ? MemCmd::WriteReq : MemCmd::ReadReq);
    packet->allocate();
    if (write) {
        std::vector<uint8_t> data(size);
        for (unsigned offset = 0; offset < size; ++offset) {
            data[offset] = (kind == Kind::InitWrite)
                ? inputByte(addr, offset)
                : outputByte(addr, offset);
        }
        packet->setData(data.data());
    }
    return packet;
}

uint8_t
SlmInitiator::inputByte(Addr addr, unsigned offset) const
{
    return static_cast<uint8_t>(((addr >> 2) + offset * 17 + payloadSeed) & 0xff);
}

uint8_t
SlmInitiator::outputByte(Addr addr, unsigned offset) const
{
    return static_cast<uint8_t>(((addr >> 2) + offset * 7 + payloadSeed + 0xa5) & 0xff);
}

const char *
SlmInitiator::phaseName() const
{
    switch (phase) {
      case Phase::Initialize: return "INITIALIZE";
      case Phase::OpReadBurst: return "SLM_READ_BURST";
      case Phase::OpWaitReads: return "SLM_WAIT_READS";
      case Phase::OpCompute: return "SLM_COMPUTE";
      case Phase::OpWriteBurst: return "SLM_WRITE_BURST";
      case Phase::OpWaitWrites: return "SLM_WAIT_WRITES";
      case Phase::OpIdle: return "SLM_IDLE";
      case Phase::Verify: return "VERIFY";
      case Phase::Done: return "DONE";
    }
    return "UNKNOWN";
}

void
SlmInitiator::writeSummary(const std::string &reason)
{
    const auto reads = computePercentiles(workReadLatencySamples);
    const auto writes = computePercentiles(workWriteLatencySamples);
    stats.p50WorkReadLatency = reads.p50;
    stats.p95WorkReadLatency = reads.p95;
    stats.p99WorkReadLatency = reads.p99;
    stats.p50WorkWriteLatency = writes.p50;
    stats.p95WorkWriteLatency = writes.p95;
    stats.p99WorkWriteLatency = writes.p99;

    std::ofstream out(summaryPath);
    if (!out.is_open()) {
        warn("%s could not write summary to %s", name(), summaryPath);
        return;
    }

    const Tick measured = measurementStarted && measuredEnd >= measuredStart
        ? measuredEnd - measuredStart : 0;
    const uint64_t payload = totalBytesRead + totalBytesWritten;
    const double bandwidth = measured
        ? static_cast<double>(payload) * sim_clock::Frequency / measured : 0.0;
    const Tick totalOpsTicks = std::accumulate(opTimes.begin(), opTimes.end(), Tick(0));
    const Tick maxOpTicks = opTimes.empty()
        ? 0 : *std::max_element(opTimes.begin(), opTimes.end());

    auto writeBreakdownMap = [&](const std::string &key,
                                 std::map<std::string, BreakdownAccum> &bmap) {
        out << "  \"" << key << "\": {\n";
        size_t idx = 0;
        for (auto &[label, acc] : bmap) {
            auto rP = computePercentiles(acc.readLatencySamples);
            auto wP = computePercentiles(acc.writeLatencySamples);
            const uint64_t bPayload = acc.bytesRead + acc.bytesWritten;
            const double bBwGBps = acc.elapsedTicks
                ? (static_cast<double>(bPayload) * sim_clock::Frequency /
                   acc.elapsedTicks / 1e9)
                : 0.0;
            out << "    \"" << label << "\": {\n"
                << "      \"ops_completed\": " << acc.opsCompleted << ",\n"
                << "      \"elapsed_ticks\": " << acc.elapsedTicks << ",\n"
                << "      \"reads_completed\": " << acc.readsCompleted << ",\n"
                << "      \"writes_completed\": " << acc.writesCompleted << ",\n"
                << "      \"bytes_read\": " << acc.bytesRead << ",\n"
                << "      \"bytes_written\": " << acc.bytesWritten << ",\n"
                << "      \"bandwidth_GBps\": " << std::setprecision(12) << bBwGBps << ",\n"
                << "      \"retries\": " << acc.retries << ",\n"
                << "      \"mean_read_latency_ticks\": "
                << (acc.readsCompleted ? acc.readLatencySum / acc.readsCompleted : 0) << ",\n"
                << "      \"p50_read_latency_ticks\": " << rP.p50 << ",\n"
                << "      \"p95_read_latency_ticks\": " << rP.p95 << ",\n"
                << "      \"p99_read_latency_ticks\": " << rP.p99 << ",\n"
                << "      \"max_read_latency_ticks\": " << acc.maxReadLatency << ",\n"
                << "      \"mean_write_latency_ticks\": "
                << (acc.writesCompleted ? acc.writeLatencySum / acc.writesCompleted : 0) << ",\n"
                << "      \"p50_write_latency_ticks\": " << wP.p50 << ",\n"
                << "      \"p95_write_latency_ticks\": " << wP.p95 << ",\n"
                << "      \"p99_write_latency_ticks\": " << wP.p99 << ",\n"
                << "      \"max_write_latency_ticks\": " << acc.maxWriteLatency << "\n"
                << "    }" << (++idx < bmap.size() ? "," : "") << "\n";
        }
        out << "  },\n";
    };

    out << "{\n"
        << "  \"gem5_revision\": \"f5c5a6e\",\n"
        << "  \"backend\": \"" << backend << "\",\n"
        << "  \"connection\": \"" << connection << "\",\n"
        << "  \"memory_settings\": \"" << memorySettings << "\",\n"
        << "  \"crossbar_settings\": \"" << crossbarSettings << "\",\n"
        << "  \"traffic_style\": \"ai_inference\",\n"
        << "  \"model_name\": \"" << modelName << "\",\n"
        << "  \"phase_mode\": \"" << phaseMode << "\",\n"
        << "  \"verify_mode\": \"" << verifyMode << "\",\n"
        << "  \"exit_reason\": \"" << reason << "\",\n"
        << "  \"verification_passed\": "
        << (verificationErrors == 0 && reason == "DSP prototype completed")
        << ",\n"
        << "  \"parameters\": {\n"
        << "    \"request_size\": " << defaultRequestSize << ",\n"
        << "    \"max_outstanding\": " << defaultMaxOutstanding << ",\n"
        << "    \"num_ops\": " << ops.size() << ",\n"
        << "    \"weight_base\": " << weightBase << ",\n"
        << "    \"weight_window_size\": " << weightWindowSize << ",\n"
        << "    \"act_base\": " << actBase << ",\n"
        << "    \"act_window_size\": " << actWindowSize << ",\n"
        << "    \"kv_base\": " << kvBase << ",\n"
        << "    \"kv_window_size\": " << kvWindowSize << ",\n"
        << "    \"output_base\": " << outputBase << ",\n"
        << "    \"output_window_size\": " << outputWindowSize << ",\n"
        << "    \"payload_seed\": " << payloadSeed << "\n"
        << "  },\n"
        << "  \"requests\": {\n"
        << "    \"attempts\": " << attempts << ",\n"
        << "    \"accepted\": " << accepted << ",\n"
        << "    \"completed\": " << completed << ",\n"
        << "    \"rejected_attempts\": " << rejected << ",\n"
        << "    \"retry_callbacks\": " << retries << ",\n"
        << "    \"peak_outstanding\": " << peakOutstanding << ",\n"
        << "    \"init_accepted\": " << initIssued << ",\n"
        << "    \"init_completed\": " << initCompletedCount << ",\n"
        << "    \"work_reads_accepted\": " << totalWorkReadsAccepted << ",\n"
        << "    \"work_reads_completed\": " << totalWorkReadsCompleted << ",\n"
        << "    \"work_writes_accepted\": " << totalWorkWritesAccepted << ",\n"
        << "    \"work_writes_completed\": " << totalWorkWritesCompleted << ",\n"
        << "    \"verify_accepted\": " << verifyIssued << ",\n"
        << "    \"verify_completed\": " << verifyCompletedCount << "\n"
        << "  },\n"
        << "  \"payload\": {\n"
        << "    \"bytes_read\": " << totalBytesRead << ",\n"
        << "    \"bytes_written\": " << totalBytesWritten << ",\n"
        << "    \"bandwidth_Bps\": " << std::setprecision(17) << bandwidth << "\n"
        << "  },\n"
        << "  \"latency_ticks\": {\n"
        << "    \"mean_read\": "
        << (totalWorkReadsCompleted ? workReadLatencySum / totalWorkReadsCompleted : 0) << ",\n"
        << "    \"max_read\": " << maxWorkReadLatency << ",\n"
        << "    \"mean_write\": "
        << (totalWorkWritesCompleted ? workWriteLatencySum / totalWorkWritesCompleted : 0) << ",\n"
        << "    \"max_write\": " << maxWorkWriteLatency << ",\n"
        << "    \"p50_read\": " << reads.p50 << ",\n"
        << "    \"p95_read\": " << reads.p95 << ",\n"
        << "    \"p99_read\": " << reads.p99 << ",\n"
        << "    \"p50_write\": " << writes.p50 << ",\n"
        << "    \"p95_write\": " << writes.p95 << ",\n"
        << "    \"p99_write\": " << writes.p99 << "\n"
        << "  },\n";

    writeBreakdownMap("phases_breakdown", phaseBreakdown);
    writeBreakdownMap("op_breakdown", opBreakdown);

    out << "  \"measurement\": {\n"
        << "    \"elapsed_ticks\": " << measured << ",\n"
        << "    \"mean_block_ticks\": "
        << (opTimes.empty() ? 0 : totalOpsTicks / opTimes.size()) << ",\n"
        << "    \"max_block_ticks\": " << maxOpTicks << ",\n"
        << "    \"block_ticks\": [";
    for (size_t i = 0; i < opTimes.size(); ++i) {
        if (i)
            out << ", ";
        out << opTimes[i];
    }
    out << "]\n  },\n"
        << "  \"verification_errors\": " << verificationErrors << "\n"
        << "}\n";
}

} // namespace gem5
