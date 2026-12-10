# Chiplet interconnect research framing

## Research question

This project asks: **under which workloads and interconnect organizations does a chiplet-based system perform better than a non-chiplet system?** The goal is to identify the workload and configuration conditions where each organization wins, rather than to claim that chiplets are universally faster.

Hold chiplet packaging assumptions fixed and outside the study. Treat system organization and interconnect topology as the variables of interest. Packaging should not drift into the comparison because it introduces additional physical and cost variables that this project is not modeling.

## Fair comparison

Use the same workload, measurement window, and total hardware budget in each comparison. Keep total compute capacity, memory capacity/bandwidth, and interconnect resources explicit and equal. This isolates the effect of partitioning and network organization instead of rewarding a design simply for having more resources.

There are two useful comparisons:

1. **Architecture comparison:** Compare a non-chiplet organization using its appropriate network with a chiplet organization using a network that represents its intended design. This answers which system organization works better under the chosen workload and resource budget.
2. **Interconnect-delay control:** Apply the same base network model to both organizations and vary added link/router delay. This helps isolate the effect of communication delay, but it does not compare topology advantages.

Chiplet packaging is not itself a topology. A chiplet system can use a star, mesh, or another network. Likewise, a chiplet count is meaningful only when the design specifies what each chiplet contains, how much compute or memory it provides, how work is mapped, and how the chiplets connect. If the study varies chiplet count, state whether per-chiplet resources stay fixed (scaling the system) or total resources stay fixed (partitioning the same system differently). The primary comparison here uses fixed total resources.

## Workloads and measurements

Begin with the repository's DSP/NPU/MCU traffic and available AI-kernel profiles, then expand the set to AI-inference workloads. For each workload, characterize:

- communication volume and the ratio of communication to computation;
- data locality and how often data or intermediate results cross chiplet boundaries;
- available parallelism, synchronization, and communication bursts;
- memory demand, including bandwidth pressure and working-set behavior.

These features help explain *why* an architecture wins. A useful evaluation reports execution/completion time, achieved bandwidth, mean and tail latency, retries or congestion indicators, and energy when the model supports a defensible energy estimate. Report correctness and configuration/resource assumptions alongside performance results. Look for crossover regions: for example, whether a topology helps once communication becomes sufficiently local, parallel, or bandwidth-intensive.

## Parameters and tradeoffs

| Parameter | Meaning and tradeoff | Evaluation value |
| --- | --- | --- |
| Link width / bandwidth | Transfer capacity per link. More capacity can reduce contention, at the cost of more interconnect resources. | High: sweep with enough offered traffic to reach a bottleneck. |
| Link latency | Transit delay across a die-to-die link. Longer paths or slower links increase communication time. | High: vary independently from bandwidth where the model permits. |
| Router latency | Time spent at each switch/router. Multi-hop networks accumulate this cost. | High once the model has actual routers and hops. |
| Endpoint outstanding requests | Amount of traffic an initiator can keep in flight. More concurrency can hide latency, until another resource saturates. | High: vary per initiator and track outstanding peaks and retries. |
| Topology | Connectivity and routing structure, such as star or mesh. It affects path length, contention, and achievable throughput. | Central research variable, but only when it changes network behavior. |
| Buffer depth / credits | Queue capacity or permission to inject traffic before downstream capacity is freed. More buffering can absorb bursts but costs storage and may hide congestion. | Important for congestion/backpressure studies; requires finite buffers and modeled credit flow. |
| Chiplet count and assignment | Number and roles of compute, memory, and I/O chiplets, including resources per chiplet and workload mapping. | Relevant only with explicit role/resource assignments and a defined scaling basis. |

Avoid changing several of these at once in initial experiments. First establish a loaded baseline and verify request totals and data correctness; then sweep one variable at a time. A flat result can mean the network is not saturated, the workload offers too little traffic, or memory/endpoint limits dominate.

## Current project model and limits

The repository now implements a two-die naive chiplet model (`--connection=chiplet_naive`, `architecture: "chiplet_naive"`) alongside the monolithic `xbar` baseline:

- **`NaiveChipletInterconnect` (`chiplet_naive`):** Connects a compute-die crossbar (`die0_xbar`) and a memory-die crossbar (`die1_xbar`) through a custom gem5 `ClockedObject` SimObject (`ChipletLink`). `ChipletLink` models fixed one-way crossing delay (`link_delay`), per-direction serialization bandwidth (`link_bandwidth`), finite request and response queues (`req_queue_size`, `resp_queue_size`), and no-credit backpressure/retry stalls (`flow_control="none"`), exposing traversal and stall counters in `stats.txt`. Parameter choices and sweep bounds are documented in [experiments/cases/mixed-ddr4-chiplet-naive.md](../experiments/cases/mixed-ddr4-chiplet-naive.md).
- **`CreditBasedChipletInterconnect` (`chiplet_star` and `chiplet_mesh`):** Remains an **unimplemented placeholder** that builds a single gem5 `NoncoherentXBar`. Its topology and `buffer_depth` settings are metadata only—they do not create a star or mesh, change hop counts, or implement credit flow. The experiment driver still explicitly rejects `architecture: "chiplet"` and `flow_control: "credit"`. Do not report `chiplet_star` or `chiplet_mesh` runs as chiplet-network results.

`chiplet_naive` enables fair, equal-resource evaluations of die-to-die delay, link bandwidth throttling, finite buffering, and no-credit backpressure against the monolithic crossbar baseline. To answer the broader multi-chiplet topology and credit-flow research questions, the model next needs explicit link-level credit flow control (`flow_control="credit"`), multi-router topologies (e.g., star/mesh or Garnet NoC integration with hop-dependent routing), and explicit chiplet-to-endpoint placement metadata under equal total hardware budgets.

## Related work

### Interconnect modeling & DSE in gem5 / chiplet simulators
- Bharadwaj, Yin, Beckmann, and Krishna, [“Kite: A Family of Heterogeneous Interposer Topologies Enabled via Accurate Interconnect Modeling”](https://doi.org/10.1109/DAC18072.2020.9218539), *ACM/IEEE DAC 2020* (HeteroGarnet / gem5 Garnet 3.0). Demonstrates why chiplet simulation in gem5 requires explicit die-to-die serialization, variable link bandwidth, crossing latency, and die-edge buffer modeling rather than uniform monolithic links.
- Li et al., [“MUG5: Modeling of Universal Chiplet Interconnect Express (UCIe) Standard Based on gem5”](https://doi.org/10.1109/ASICON58565.2023.10396422), *IEEE ASICON 2023*. Validates event-driven D2D link traversal and protocol-level retry modeling inside gem5.
- DICE, “DICE: Detailed Inter-Chiplet End-to-End PHY Modeling for Accurate Chiplet Simulation,” *arXiv:2607.24221*, 2026. Shows in gem5 how PHY-boundary retransmissions and backpressure cascade into end-to-end tail latency spikes.
- Iff et al., [“RapidChiplet: A Toolchain for Rapid Design Space Exploration of Inter-Chiplet Interconnects”](https://doi.org/10.1145/3719276.3725170), *ACM Computing Frontiers 2025*. Relevant to interconnect topology, link bandwidth, placement, finite VC buffer sizing, and rapid latency/throughput exploration.

### Chiplet architectures, D2D standards, and AI-workload bottlenecks
- Shao et al., “Simba: Scaling Deep-Learning Inference with Multi-Chip-Module-Based Architecture,” *IEEE/ACM MICRO 2019*. Demonstrates how inter-chiplet Network-on-Package (NoP) bandwidth (`100 GB/s` aggregate across 4 edges) and latency (`20 ns/hop` baseline) bottleneck tiled DNN workloads with low cross-tile reuse.
- Kannan, Enright Jerger, and Loh, “Enabling Interposer-based Disintegration of Multi-core Processors,” *IEEE/ACM MICRO 2015*. Establishes domain-crossing FIFO latency tolerance (`3–4` cycles) needed for disintegrated systems to match monolithic performance.
- Yin et al., [“Modular Routing Design for Chiplet-Based Systems”](https://doi.org/10.1109/ISCA.2018.00066), *ACM/IEEE ISCA 2018*. Decouples intra-chiplet networks from inter-chiplet boundary routing and deadlock/flow control.
- Vivet et al., “IntAct: A 96-Core Processor with Six Chiplets 3D-Stacked on an Active Interposer with Distributed Interconnects and Integrated Power Management,” *IEEE ISSCC 2020* / *IEEE JSSC 2021*. Reports silicon-measured `0.6 ns/mm` active-interposer D2D latency.
- Naffziger et al., [“Pioneering Chiplet Technology and Design for the AMD EPYC™ and Ryzen™ Processor Families”](https://doi.org/10.1109/ISCA52012.2021.00014), *ACM/IEEE ISCA 2021* (and *IEEE ISSCC 2020*). Characterizes commercial CCD-to-IOD Infinity Fabric disaggregation across organic packages.
- Das Sharma et al., “Universal Chiplet Interconnect Express (UCIe): An Open Industry Standard for Innovations With Chiplets at Package Level,” *IEEE TCPMT 2022* (and *UCIe Specification Rev. 1.1*, 2023), and Farjadrad & Vinnakota, [“A Bunch-of-Wires (BoW) Interface for Interchiplet Communication”](https://doi.org/10.1109/MM.2019.2950352), *IEEE Micro 2020* (and *IEEE HOTI 2019*). Anchor D2D latency (`< 2 ns` PHY), per-lane bandwidth scaling (`8–32 GB/s` for x16 links), and credit-based flow control.
- Liu, Li, and Yin, [“Review of chiplet-based design: system architecture and interconnection”](https://doi.org/10.1007/s11432-023-3926-8), *Science China Information Sciences 2024*, and Pal et al., [“Design Space Exploration for Chiplet-Assembly-Based Processors”](https://doi.org/10.1109/TVLSI.2020.2968904), *IEEE TVLSI 2020*. Broad reviews of cross-die latency and architecture/package co-optimization tradeoffs.

These papers motivate the design dimensions; the project should use its own workload and equal-resource assumptions to determine which conditions matter for its target systems.
