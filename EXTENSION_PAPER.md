# RAPAF: Related Papers and Potential Research Directions

## Purpose

This document connects potential RAPAF extensions to existing research and identifies questions that could guide a future paper.

The proposed investigations are not established contributions. Their novelty and value must be assessed against prior work and experimental results.

## Overall Research Direction

**Possible paper title:**
Configurable Traffic Management for Heterogeneous Chiplet Systems:
An Incremental Evaluation of Arbitration, Bypass, and Admission Control

**Central question:**
How do traffic-management mechanisms affect latency, throughput, and QoS compliance across configurable heterogeneous chiplet systems?

RAPAF would support arbitrary combinations of supported CPU, GPU, NPU, DSP, MCU, and memory instances. Users would configure chiplet placement, connectivity, workloads, initial policy parameters, and adaptation methods.

Existing configurations would remain reusable presets. Policy implementations would operate on initiators or traffic classes independently of configuration names.

## 1. Weighted and Adaptive Arbitration

### Relevant papers

- **[1] Fair Rate Packet Arbitration in Network-on-Chip**
  Investigates weighted round-robin arbitration based on contending flows and an approximate age-based arbitration scheme.

- **[2] Adaptively Weighted Round-Robin Arbitration for Equality of Service in a Many-Core Network-on-Chip**
  Adjusts arbitration weights to improve global fairness across traffic patterns, with RTL implementation and synthesis.

### Potential investigation

Compare equal-weight RR, fixed WRR, and adaptive WRR under heterogeneous latency and bandwidth objectives.

Expose initial weights, service accounting units, adaptation signals, update intervals, and adjustment bounds.

**Example:** An NPU generates sustained traffic while a DSP produces intermittent bursts. A fixed allocation may favor one workload phase; adaptive weights may respond to the DSP burst and restore NPU service afterward.

**Research question:** When does adaptation improve the latency–throughput trade-off compared with a sweep of reasonable fixed weights?

The proposed objective differs from equality of service: different classes may intentionally receive different treatment.

## 2. Idle and Contention-Aware Bypass

### Relevant papers

- **[3] Efficient Bypass in Mesh and Torus NoCs**
  Introduces Non-Empty Buffer Bypass (NEBB), extending bypass opportunities beyond completely empty intermediate buffers.

- **[4] BuffeRS: A Buffer Reservation Scheduling Strategy for Router Bypassing in NoCs and Multichiplet Networks**
  Investigates contention-free path allocation and destination-buffer availability for bypass traffic, including multichiplet networks.

### Potential investigation

Begin with idle-path bypass. Evaluate more permissive bypass conditions separately.

**Example:** An MCU request arrives between NPU bursts and avoids normal buffering/arbitration delay. A later arrival may overlap the next NPU transfer and introduce interference.

**Research question:** Which combinations of traffic gaps, transfer sizes, downstream capacity, and offered load allow useful latency reductions with limited interference?

Sweep request arrival offsets and inspect both request and response paths.

Bypass must retain credits, ordering, serialization, and physical delay. It provides no timing benefit if the model already forwards uncontended requests at the earliest legal opportunity.

NEBB and BuffeRS use detailed router mechanisms; reproducing them faithfully would require more than adding a fast path to a transaction-level link.

## 3. Urgency-Based Service and Mixed QoS Contracts

### Relevant papers

- **[5] A Bandwidth Control Arbitration for SoC Interconnections Performing Applications with Task Dependencies**
  Studies arbitration policies and proposes opportunistic service with budgets and debt accounting.

- **[6] SQUASH: Simple QoS-Aware High-Performance Memory Scheduler for Heterogeneous Systems with Hardware Accelerators**
  Uses accelerator progress and deadline requirements to guide memory scheduling while considering heterogeneous application behavior.

### Potential investigation

Combine configurable service budgets with bounded age- or deadline-based overrides.

Attach QoS contracts independently of the scheduler:

| Contract | Evaluation behavior |
|---|---|
| Best effort | Report performance without mandatory QoS targets |
| Soft constraint | Record violations and mark a soft failure when tolerance is exceeded |
| Hard constraint | Fail the experiment on violation; optionally stop immediately |

**Example:** DSP requests receive a soft latency objective, MCU transactions receive a hard deadline, and NPU traffic receives best-effort service. The scheduler may adapt before a violation, while an independent monitor determines compliance.

**Research question:** Can bounded urgency overrides improve contract compliance without excessive throughput loss or starvation?

SQUASH schedules memory requests. Applying its principles to link arbitration is a separate investigation.

Passing tested hard constraints does not prove a universal deadline guarantee.

## 4. Dynamic Buffer and Credit Allocation

### Relevant paper

- **[7] ViChaR: A Dynamic Virtual Channel Regulator for Network-on-Chip Routers**
  Dynamically allocates virtual channels and buffer resources according to traffic conditions.

### Potential investigation

Compare fixed partitions, shared capacity, and minimum reservations with a shared pool.

**Example:** An inactive GPU leaves reserved capacity unused while an NPU is blocked. Borrowing that capacity may improve utilization, but the GPU's return can expose delayed capacity recovery.

**Research question:** How do allocation and reservation policies affect utilization, tail latency, and recovery after traffic-phase changes?

Keep total buffer capacity constant. Distinguish buffer allocation from credit accounting: capacity already reserved by outstanding traffic cannot be reassigned as though it were free.

## 5. Adaptive Outstanding-Request Limits

### Relevant paper

- **[8] HAT: Heterogeneous Adaptive Throttling for On-Chip Networks**
  Controls source injection using application characteristics and network load, reducing interference from bandwidth-intensive applications.

### Potential investigation

Adapt initiator concurrency using queue occupancy, credit stalls, or latency feedback.

**Example:** Additional NPU outstanding requests stop improving throughput but increase contention. A controller reduces issuance during DSP bursts and restores concurrency afterward.

**Research question:** Can adaptive outstanding limits improve the latency–throughput trade-off across changing workloads compared with fixed limits?

HAT adjusts injection rate. Outstanding-request control is related but has different dynamics: reducing a limit does not remove requests already in flight.

## 6. Portability Across System Configurations

This direction evaluates whether the same mechanisms and policy interfaces remain useful across different hardware compositions.

| System | Example service objectives |
|---|---|
| DSP/NPU/MCU | DSP/MCU latency and NPU bandwidth |
| CPU/GPU/NPU | Selected CPU demand latency and accelerator throughput/deadlines |
| Multiple CPUs/SHUB | Per-source fairness, aging, and workload-group objectives |
| Custom mixtures | User-defined objectives for individual initiators or classes |

**Research question:** Can shared policy implementations achieve useful trade-offs across configurations through parameter changes alone?

Traffic classification should reflect workload requirements rather than assuming that every CPU is latency-sensitive or every accelerator is bandwidth-oriented.

Request-type classification is available only where the initiator exposes that information. Transport adapters must enforce the ordering and protocol requirements of each supported system.

## Incremental Experimental Method

1. Establish the credit-based baseline with a defined scheduler.
2. Compare equal-weight RR with unequal-weight WRR.
3. Add idle bypass to the same WRR configuration.
4. Investigate urgency overrides, adaptive weights, dynamic allocation, and adaptive outstanding limits separately.
5. Combine mechanisms only after their individual effects are understood.
6. Repeat selected experiments across existing presets and custom compositions.

Within paired comparisons, keep workloads, physical link parameters, total buffering, and memory settings fixed.

If queue organization changes, include a control to distinguish its effect from the scheduling policy.

Begin with directed tests, then evaluate representative mixed workloads covering light load, bursts, saturation, phase changes, and infeasible QoS demands.

Measure:

- Per-initiator mean and tail latency.
- Throughput and workload completion time.
- QoS violation frequency and magnitude.
- Waiting time, fairness, and progress.
- Credit stalls, queue occupancy, and mechanism-specific counters.
- Correctness, accepted-request completion, ordering, and credit conservation.

Use arrival-offset sweeps for timing-sensitive experiments and multiple seeds for randomized traffic.

## Potential Paper Contribution

A focused first paper could evaluate fixed/adaptive WRR and idle bypass across multiple heterogeneous configurations.

The contribution would need to establish:

- A reproducible, configurable evaluation method.
- Controlled comparisons that isolate each mechanism.
- Evidence explaining when policies help, hurt, or provide no benefit.
- Whether findings generalize across hardware compositions.

Combining established mechanisms alone does not establish novelty. Stronger claims require comparison with relevant prior policies and evidence supporting a specific new mechanism, insight, or methodology.

## References

[1] F. Guderian, E. Fischer, M. Winter, and G. Fettweis.
“Fair Rate Packet Arbitration in Network-on-Chip.”
IEEE International SOC Conference, 2011.
https://doi.org/10.1109/SOCC.2011.6085085
Author-hosted PDF:
https://www.vodafone-chair.org/pbls/legacy/f-guderian/Fair_Rate_Packet_Arbitration_in_Network-on-Chip.pdf

[2] H. Park and K. Choi.
“Adaptively Weighted Round-Robin Arbitration for Equality of Service
in a Many-Core Network-on-Chip.”
IET Computers & Digital Techniques, 10(1), pp. 37–44, 2016.
https://doi.org/10.1049/iet-cdt.2015.0049

[3] I. Pérez, E. Vallejo, and R. Beivide.
“Efficient Bypass in Mesh and Torus NoCs.”
Journal of Systems Architecture, 108, 101832, 2020.
https://doi.org/10.1016/j.sysarc.2020.101832
Open manuscript: https://arxiv.org/abs/2012.05136

[4] “BuffeRS: A Buffer Reservation Scheduling Strategy for Router
Bypassing in NoCs and Multichiplet Networks.”
IEEE Transactions on Computer-Aided Design of Integrated Circuits
and Systems, 45(6), pp. 2635–2648, 2026.
First published online October 2025.
https://doi.org/10.1109/TCAD.2025.3624677
Discussion here is based on the publisher's abstract.

[5] S. Ibarra-Delgado et al.
“A Bandwidth Control Arbitration for SoC Interconnections Performing
Applications with Task Dependencies.”
Micromachines, 11(12), 1063, 2020.
https://doi.org/10.3390/mi11121063

[6] H. Usui, L. Subramanian, K. Chang, and O. Mutlu.
“SQUASH: Simple QoS-Aware High-Performance Memory Scheduler
for Heterogeneous Systems with Hardware Accelerators.”
SAFARI Technical Report No. 2015-003, 2015.
https://people.inf.ethz.ch/omutlu/pub/squash_heterogeneous_memory_scheduler_cmu-safari-tr15.pdf

[7] C. A. Nicopoulos et al.
“ViChaR: A Dynamic Virtual Channel Regulator for Network-on-Chip Routers.”
MICRO, pp. 333–344, 2006.
https://doi.org/10.1109/MICRO.2006.50

[8] K. Chang, R. Ausavarungnirun, C. Fallin, and O. Mutlu.
“HAT: Heterogeneous Adaptive Throttling for On-Chip Networks.”
SBAC-PAD, 2012.
https://pdl.cmu.edu/ftp/associated/sbacpad2012_hat_abs.shtml
