#include "configuration/configurationA/traffic_run_coordinator.hh"

#include <algorithm>

#include "sim/sim_exit.hh"

namespace gem5
{

TrafficRunCoordinator::TrafficRunCoordinator(
    const TrafficRunCoordinatorParams &p)
    : ClockedObject(p), expectedAgents(p.expected_agents)
{
}

void
TrafficRunCoordinator::agentFinished(const std::string &reason, int exitCode)
{
    if (done)
        return;

    if (exitCode != 0) {
        done = true;
        exitSimLoop(reason, exitCode);
        return;
    }

    if (++finishedAgents >= expectedAgents) {
        done = true;
        exitSimLoop("all agents completed", 0);
    }
}

void
TrafficRunCoordinator::updatePeerTelemetry(
    RequestorID id, bool latencySensitive, bool burstActive,
    Tick baselineReadLat, Tick recentMeanReadLat, Tick now)
{
    auto &entry = peerTelemetry[id];
    entry.latencySensitive = latencySensitive;
    entry.burstActive = burstActive;
    entry.baselineReadLatency = baselineReadLat;
    entry.recentMeanReadLatency = recentMeanReadLat;
    entry.lastUpdateTick = now;
}

double
TrafficRunCoordinator::maxSensitivePeerInflation(
    RequestorID caller, Tick now, Tick maxAge) const
{
    double maxInflation = 0.0;
    for (const auto &kv : peerTelemetry) {
        const RequestorID id = kv.first;
        const PeerTelemetry &entry = kv.second;
        if (id == caller || !entry.latencySensitive || !entry.burstActive)
            continue;
        if (now < entry.lastUpdateTick || (now - entry.lastUpdateTick) > maxAge)
            continue;
        const double inflation =
            (entry.baselineReadLatency > 0 &&
             entry.recentMeanReadLatency > entry.baselineReadLatency) ?
            static_cast<double>(entry.recentMeanReadLatency -
                                entry.baselineReadLatency) /
                static_cast<double>(entry.baselineReadLatency) :
            0.0;
        maxInflation = std::max(maxInflation, std::max(inflation, 0.0));
    }
    return maxInflation;
}

bool
TrafficRunCoordinator::anySensitivePeerActive(
    RequestorID caller, Tick now, Tick maxAge) const
{
    for (const auto &kv : peerTelemetry) {
        const RequestorID id = kv.first;
        const PeerTelemetry &entry = kv.second;
        if (id == caller || !entry.latencySensitive || !entry.burstActive)
            continue;
        if (now >= entry.lastUpdateTick &&
            (now - entry.lastUpdateTick) <= maxAge) {
            return true;
        }
    }
    return false;
}

} // namespace gem5

