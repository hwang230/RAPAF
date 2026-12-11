#ifndef __DSP_PROTO_TRAFFIC_RUN_COORDINATOR_HH__
#define __DSP_PROTO_TRAFFIC_RUN_COORDINATOR_HH__

#include <string>
#include <unordered_map>

#include "mem/request.hh"
#include "params/TrafficRunCoordinator.hh"
#include "sim/clocked_object.hh"

namespace gem5
{

class TrafficRunCoordinator : public ClockedObject
{
  public:
    struct PeerTelemetry
    {
        bool latencySensitive = false;
        bool burstActive = false;
        Tick baselineReadLatency = 0;
        Tick recentMeanReadLatency = 0;
        Tick lastUpdateTick = 0;
    };

  private:
    const unsigned expectedAgents;
    unsigned finishedAgents = 0;
    bool done = false;
    std::unordered_map<RequestorID, PeerTelemetry> peerTelemetry;

  public:
    TrafficRunCoordinator(const TrafficRunCoordinatorParams &p);
    void agentFinished(const std::string &reason, int exitCode);
    void updatePeerTelemetry(RequestorID id, bool latencySensitive,
                             bool burstActive, Tick baselineReadLat,
                             Tick recentMeanReadLat, Tick now);
    double maxSensitivePeerInflation(RequestorID caller, Tick now,
                                     Tick maxAge) const;
    bool anySensitivePeerActive(RequestorID caller, Tick now,
                                Tick maxAge) const;
};

} // namespace gem5

#endif

