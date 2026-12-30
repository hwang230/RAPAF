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

#ifndef __DSP_PROTO_SLM_INITIATOR_HH__
#define __DSP_PROTO_SLM_INITIATOR_HH__

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/statistics.hh"
#include "configuration/configurationA/traffic_run_coordinator.hh"
#include "mem/port.hh"
#include "params/SlmInitiator.hh"
#include "sim/clocked_object.hh"
#include "sim/system.hh"

namespace gem5
{

class SlmInitiator : public ClockedObject
{
  private:
    enum class Phase {
        Initialize,
        OpReadBurst,
        OpWaitReads,
        OpCompute,
        OpWriteBurst,
        OpWaitWrites,
        OpIdle,
        Verify,
        Done
    };

    enum class Kind { InitWrite, WorkRead, WorkWrite, VerifyRead };

    struct OpSpec
    {
        uint64_t opId = 0;
        std::string phase;
        unsigned layer = 0;
        unsigned step = 0;
        std::string opName;
        uint64_t weightReads = 0;
        uint64_t actReads = 0;
        uint64_t kvReads = 0;
        uint64_t outputWrites = 0;
        uint64_t kvWrites = 0;
        Tick computeDelay = 0;
        unsigned requestSize = 64;
        unsigned stride = 64;
        unsigned maxOutstanding = 16;
        Tick requestSpacing = 0;
        Tick idleGap = 0;
        unsigned resetFlags = 0;

        uint64_t totalReads() const
        {
            return weightReads + actReads + kvReads;
        }
        uint64_t totalWrites() const
        {
            return outputWrites + kvWrites;
        }
    };

    struct Transaction
    {
        Kind kind;
        size_t opIndex;
        uint64_t index;
        unsigned reqSize;
        bool checkReadback;
        Tick accepted;
    };

    struct BreakdownAccum
    {
        uint64_t opsCompleted = 0;
        uint64_t readsCompleted = 0;
        uint64_t writesCompleted = 0;
        uint64_t bytesRead = 0;
        uint64_t bytesWritten = 0;
        uint64_t retries = 0;
        Tick elapsedTicks = 0;
        uint64_t readLatencySum = 0;
        uint64_t writeLatencySum = 0;
        Tick maxReadLatency = 0;
        Tick maxWriteLatency = 0;
        std::vector<Tick> readLatencySamples;
        std::vector<Tick> writeLatencySamples;
    };

    class InitiatorPort : public RequestPort
    {
      private:
        SlmInitiator &owner;

      public:
        InitiatorPort(const std::string &name, SlmInitiator &owner)
            : RequestPort(name), owner(owner)
        {}

      protected:
        bool recvTimingResp(PacketPtr pkt) override;
        void recvReqRetry() override;
        void recvRangeChange() override;
    };

    struct SlmInitiatorStats : public statistics::Group
    {
        SlmInitiatorStats(statistics::Group *parent);
        statistics::Scalar attempts;
        statistics::Scalar accepted;
        statistics::Scalar completed;
        statistics::Scalar rejected;
        statistics::Scalar retryCallbacks;
        statistics::Scalar peakOutstanding;
        statistics::Scalar initAccepted;
        statistics::Scalar initCompleted;
        statistics::Scalar verifyAccepted;
        statistics::Scalar verifyCompleted;
        statistics::Scalar workReadsAccepted;
        statistics::Scalar workReadsCompleted;
        statistics::Scalar workWritesAccepted;
        statistics::Scalar workWritesCompleted;
        statistics::Scalar payloadBytesRead;
        statistics::Scalar payloadBytesWritten;
        statistics::Scalar workReadLatency;
        statistics::Scalar workWriteLatency;
        statistics::Scalar maxWorkReadLatency;
        statistics::Scalar maxWorkWriteLatency;
        statistics::Scalar p50WorkReadLatency;
        statistics::Scalar p95WorkReadLatency;
        statistics::Scalar p99WorkReadLatency;
        statistics::Scalar p50WorkWriteLatency;
        statistics::Scalar p95WorkWriteLatency;
        statistics::Scalar p99WorkWriteLatency;
        statistics::Scalar measuredTicks;
        statistics::Scalar opsCompleted;
        statistics::Scalar verificationErrors;
    } stats;

    void loadSchedule();
    void validateParameters() const;
    void drive();
    void scheduleDrive(Tick when);
    bool makePending();
    void acceptPending();
    void updateWatchdog(bool madeProgress);
    void watchdogExpired();
    bool recvTimingResp(PacketPtr pkt);
    void recvReqRetry();
    void recvRangeChange();
    void responseComplete(const Transaction &transaction, PacketPtr pkt);
    void beginCompute();
    void beginWrites();
    void finishOp();
    void beginVerify();
    void finish(const std::string &reason, int exit_code);
    void writeSummary(const std::string &reason);

    PacketPtr makePacket(Addr addr, unsigned size, bool write, Kind kind);
    uint8_t inputByte(Addr addr, unsigned offset) const;
    uint8_t outputByte(Addr addr, unsigned offset) const;
    Addr initAddr(uint64_t idx) const;
    Addr opReadAddr(const OpSpec &op, uint64_t idx, bool &check) const;
    Addr opWriteAddr(const OpSpec &op, uint64_t idx) const;
    unsigned activeMaxOutstanding() const;
    Tick activeRequestSpacing() const;
    const char *phaseName() const;

    System *const system;
    const RequestorID requestorId;
    InitiatorPort port;
    EventFunctionWrapper driveEvent;
    EventFunctionWrapper computeEvent;
    EventFunctionWrapper idleEvent;
    EventFunctionWrapper timeoutEvent;

    const std::string schedulePath;
    const Addr weightBase;
    const unsigned weightWindowSize;
    const Addr actBase;
    const unsigned actWindowSize;
    const Addr kvBase;
    const unsigned kvWindowSize;
    const Addr outputBase;
    const unsigned outputWindowSize;
    const unsigned defaultRequestSize;
    const unsigned cacheLineSize;
    const unsigned defaultMaxOutstanding;
    const Tick defaultRequestSpacing;
    const unsigned payloadSeed;
    const std::string verifyMode;
    const unsigned sampleVerifyCount;
    const Tick timeout;
    const std::string summaryPath;
    const std::string backend;
    const std::string connection;
    const std::string memorySettings;
    const std::string crossbarSettings;
    const std::string modelName;
    const std::string phaseMode;
    TrafficRunCoordinator *const coordinator;

    std::vector<OpSpec> ops;
    uint64_t initWeightSlots = 0;
    uint64_t initActSlots = 0;
    uint64_t initKvSlots = 0;
    uint64_t initTotalSlots = 0;
    uint64_t verifyTotalSlots = 0;
    uint64_t outputSlotsWritten = 0;

    Phase phase = Phase::Initialize;
    PacketPtr pendingPacket = nullptr;
    Transaction pendingTransaction{};
    std::unordered_map<PacketPtr, Transaction> outstanding;

    Tick nextSendTick = 0;
    Tick lastProgressTick = 0;
    Tick measuredStart = 0;
    Tick measuredEnd = 0;
    Tick opStartTick = 0;
    size_t currentOpIndex = 0;

    uint64_t initIssued = 0;
    uint64_t initCompletedCount = 0;
    uint64_t opReadIssued = 0;
    uint64_t opReadCompleted = 0;
    uint64_t opWriteIssued = 0;
    uint64_t opWriteCompleted = 0;
    uint64_t verifyIssued = 0;
    uint64_t verifyCompletedCount = 0;

    uint64_t weightCursor = 0;
    uint64_t actCursor = 0;
    uint64_t kvReadCursor = 0;
    uint64_t kvWriteCursor = 0;
    uint64_t outputCursor = 0;

    uint64_t totalWorkReadsAccepted = 0;
    uint64_t totalWorkReadsCompleted = 0;
    uint64_t totalWorkWritesAccepted = 0;
    uint64_t totalWorkWritesCompleted = 0;
    uint64_t totalBytesRead = 0;
    uint64_t totalBytesWritten = 0;
    uint64_t attempts = 0;
    uint64_t accepted = 0;
    uint64_t completed = 0;
    uint64_t rejected = 0;
    uint64_t retries = 0;
    uint64_t peakOutstanding = 0;
    uint64_t verificationErrors = 0;
    uint64_t workReadLatencySum = 0;
    uint64_t workWriteLatencySum = 0;
    Tick maxWorkReadLatency = 0;
    Tick maxWorkWriteLatency = 0;
    std::vector<Tick> workReadLatencySamples;
    std::vector<Tick> workWriteLatencySamples;
    std::vector<Tick> opTimes;
    std::map<std::string, BreakdownAccum> phaseBreakdown;
    std::map<std::string, BreakdownAccum> opBreakdown;

    bool requestBlocked = false;
    bool rangesChanged = false;
    bool measurementStarted = false;
    bool finished = false;

  public:
    SlmInitiator(const SlmInitiatorParams &p);

    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
    void init() override;
    void startup() override;
};

} // namespace gem5

#endif // __DSP_PROTO_SLM_INITIATOR_HH__
