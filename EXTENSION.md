# RAPAF Extension Directions

## Goal

Extend RAPAF into a modular system builder where users can:

- Instantiate any combination of supported CPU, GPU, NPU, DSP, MCU, and memory components.
- Assign workloads and parameters to individual instances.
- Place components on chiplets and define their connectivity.
- Select traffic-management mechanisms and configure their parameters.
- Reuse existing configurations as presets or construct new systems.

These directions build on the report’s planned credit-based links, caching, additional configurations, and multi-chiplet support.

## Modular Traffic Management

Separate hardware composition from traffic-management policy. Apply reusable policies at link transmitters, crossbar outputs, or SHUB outputs through compatible adapters.

Policies may operate on individual initiators, groups, or request classes. Preserve source identity and ordering information across the system.

| Extension | Configurable details | Investigation |
|---|---|---|
| Weighted round robin | Initial weights, service accounting unit, grouping | Balance latency-sensitive traffic against bandwidth-heavy traffic |
| Adaptive weights | Method, signals, targets, update interval, bounds | Respond to changing traffic phases |
| Idle-path bypass | Enablement, eligible classes, availability conditions | Reduce buffering/arbitration delay during uncontended periods |
| Urgency bypass | Age/deadline thresholds, override budget, consecutive-grant limit | Improve tail latency under contention |
| Dynamic buffer/credit allocation | Fixed/shared allocation, reservations, borrowing rules | Use idle capacity while retaining service for other classes |
| Adaptive outstanding limits | Controlled sources, congestion signals, update interval, bounds | Reduce excess concurrency after throughput saturates |

Adaptive methods may use request age, bandwidth deficit, queue occupancy, or a configurable combination. Each implemented method should be reusable across compatible system configurations.

Policies must preserve credit conservation, transaction ordering, bandwidth limits, and modeled physical delay.

## Configurable QoS Contracts

Attach contracts to initiators or traffic classes independently of the scheduling algorithm.

| Mode | Behavior |
|---|---|
| Best effort | Report performance without mandatory QoS acceptance targets |
| Soft constraint | Record violations; mark a soft failure when configured tolerance is exceeded; continue |
| Hard constraint | Mark the experiment failed on violation; optionally stop immediately |

Contracts define the metric, measurement scope, threshold, and applicable tolerance or observation window.

Possible objectives include transaction latency, queue waiting time, workload completion deadlines, and demand-aware minimum bandwidth.

Correctness and protocol requirements remain mandatory in every mode. Passing hard constraints in tested workloads does not establish a universal deadline guarantee.

## Example Motivation

A system contains latency-sensitive DSP/MCU traffic and bandwidth-intensive NPU traffic.

WRR may improve DSP/MCU latency at some NPU throughput cost. Adaptive weights may respond better to workload phases. Idle bypass may reduce latency during gaps between NPU bursts, while urgency bypass may help during sustained contention.

These benefits and costs must be measured. An idle link does not guarantee zero downstream interference, and bypass provides no timing benefit if the model has no buffering/arbitration delay to remove.

The same mechanisms can serve CPU/GPU/NPU or multi-CPU systems by changing traffic classifications, objectives, and parameters.

## Incremental Evaluation

Keep system composition and physical resources fixed within each comparison:

1. Establish a credit-based baseline with a defined scheduler.
2. Evaluate equal-weight RR, then unequal-weight WRR.
3. Add idle bypass to the same WRR configuration.
4. Investigate urgency bypass, adaptive weights, dynamic allocation, and adaptive outstanding limits separately.
5. Combine mechanisms only after their individual effects are understood.

Control for queue reorganization when comparing schedulers.

Begin with directed tests, then mixed workloads covering light load, bursts, saturation, and phase changes. Sweep arrival offsets for timing-sensitive behavior.

Measure per-initiator latency, throughput, completion time, stalls, fairness, QoS violations, and mechanism-specific counters. Validate accepted-request completion, byte accuracy, ordering, and credit accounting.

Use the same experiment structure across configurations to determine where each mechanism helps and which parameters explain the trade-offs.
