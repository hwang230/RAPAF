# Mixed DDR4 chiplet baseline

[chiplet-naive-setting.json](chiplet-naive-setting.json) uses the same synthetic workload, DDR4 memory, and 1 GHz system clock as [mixed-ddr4.json](mixed-ddr4.json). The DSP, NPU, and MCU can have up to 1, 8, and 1 accepted transactions in flight, respectively.

| Field | Baseline | Meaning |
|---|---|---|
| `architecture` | `"chiplet_naive"` | Architecture selected by the experiment driver. |
| `connection` | `"chiplet_naive"` | Topology selected by the gem5 configuration. |
| `interconnect.width` | `16` | Crossbar width in bytes. |
| `interconnect.frontend_latency` | `1` | Crossbar front-end latency in cycles. |
| `interconnect.forward_latency` | `1` | Crossbar forwarding latency in cycles. |
| `interconnect.response_latency` | `1` | Crossbar response latency in cycles. |
| `interconnect.link_delay` | `"5ns"` | Fixed one-way link delay. A read round trip adds 10 ns of fixed link delay, plus serialization and any queueing. |
| `interconnect.link_bandwidth` | `"16GiB/s"` | Link serialization rate per direction. |
| `interconnect.req_queue_size` | `16` | Packet slots from initiators to memory. |
| `interconnect.resp_queue_size` | `16` | Packet slots from memory back to initiators. |
| `interconnect.flow_control` | `"none"` | Selects the no-credit model. Full queues still cause gem5 backpressure and retries. The value `"credit"` is reserved for a later model. |

At 1 GHz, each crossbar cycle is 1 ns. The link delay is specified in nanoseconds and stays fixed if the clock changes.

## Research-grounded parameter justification

The baseline values in [chiplet-naive-setting.json](chiplet-naive-setting.json) and the sweep ranges in [suite-b.json](suite-b.json) and [chiplet-naive-grid-search.json](chiplet-naive-grid-search.json) are anchored to published die-to-die (D2D) interconnect standards, chiplet prototypes, and memory-channel bandwidth bounds:

| Parameter | Baseline | Sweep values | Published literature / standard basis | Modeling role in RAPAF |
|---|---|---|---|---|
| `interconnect.link_delay` (one-way) | `"5ns"` | Fixed `"5ns"` in [suite-b.json](suite-b.json) (vs. monolithic `xbar`); optional `"2ns"`, `"5ns"`, `"15ns"`, `"30ns"` sensitivity | **2 ns:** UCIe 1.1 FDI-to-bump-to-FDI target (`< 2 ns`, Das Sharma et al. / UCIe Spec); OCP ODSA BoW standard PHY (`< 2–4 ns`, Farjadrad & Vinnakota, *IEEE Micro 2020*); ~3 mm on IntAct active interposer (`0.6 ns/mm`, Vivet et al., *ISSCC 2020* / *JSSC 2021*); 3–4 cycle domain-crossing FIFO at 1 GHz (Kannan et al., *MICRO 2015*).<br>**5 ns:** Mid-range D2D link + adapter/CDC (UCIe flit/protocol stack overhead; BoW bus-to-bus; ~`3.5 ns` Intel AIB PHY + link layer; ~8 mm on IntAct).<br>**15 ns:** Organic-substrate / FEC-enabled / multi-hop inter-chiplet traversal (BoW with FEC `< 15 ns`; approaching Simba's `20 ns/hop` baseline NoP latency, Shao et al., *MICRO 2019*; AMD Infinity Fabric CCD-to-IOD SerDes + `≥ 2`-cycle switch hops across organic substrate, Naffziger et al., *ISSCC 2020* / *ISCA 2021*).<br>**30 ns:** Upper-bound multi-hop / long-reach SerDes stress point (`60 ns` RTT, comparable to DDR4 row-miss latency and >1 Simba NoP hop) to expose latency crossover regimes. | Suite B pins `chiplet_naive` at the `5ns` baseline against monolithic `xbar` across `OT = 1..256` (all fixed delays underperform `xbar`, so `5ns` gives a clean head-to-head comparison without redundant curves). |
| `interconnect.link_bandwidth` (per direction) | `"16GiB/s"` | `"4GiB/s"`, `"8GiB/s"`, `"16GiB/s"`, `"32GiB/s"` ([chiplet-naive-grid-search.json](chiplet-naive-grid-search.json)) | A single UCIe-S x16 standard-package module delivers **8 GB/s** at 4 GT/s, **16 GB/s** at 8 GT/s, and **32 GB/s** at 16 GT/s per direction (UCIe 1.1, Das Sharma et al.); Simba's 4-edge GRS package achieves 100 GB/s total (~25 GB/s per edge, Shao et al., *MICRO 2019*). Relative to our memory targets, single-channel DDR4-2400 peaks at **19.2 GB/s** (~17.9 GiB/s, JEDEC JESD79-4) and one HBM2-2000 channel (2 × 64-bit pseudo-channels at 2 GT/s) peaks at **32 GB/s** (~29.8 GiB/s, JEDEC JESD235A / Jun et al., *IEEE IMW 2017*). | `4–8 GiB/s` intentionally tests link-bottlenecked regimes below DDR4; `16 GiB/s` (~17.2 GB/s) matches a UCIe-S x16 @ 8 GT/s link near 1× DDR4; `32 GiB/s` (~34.4 GB/s) matches a UCIe-S x16 @ 16 GT/s link and exceeds 1-channel HBM2-2000 peak so HBM2 can operate without link-bandwidth throttling. |
| `interconnect.req_queue_size` & `resp_queue_size` (packet slots, 64 B/packet) | `16` | `2`, `4`, `8`, `16` ([chiplet-naive-grid-search.json](chiplet-naive-grid-search.json)) | Cycle-accurate chiplet NoC evaluations (e.g., RapidChiplet + BookSim2, Iff et al., *Computing Frontiers 2025*; HeteroGarnet/Kite, Bharadwaj et al., *DAC 2020*) highlight die-edge buffer depth as a primary tradeoff between backpressure throughput stalls and queueing/tail latency (with 8-flit per-VC baselines). By Little's Law, the bandwidth-delay product at `16 GiB/s` and `10 ns` RTT is ~`172 B` (~3 cache-line packets), while NPU bursts inject up to `8–32` requests in flight. | `2–4` slots model under-provisioned queues to trigger no-credit backpressure and retry storms; `8` slots sit near single-VC capacity; `16` slots absorb baseline bursts cleanly. |
| `interconnect.width` & crossbar latencies | `16` B/cycle; `1`/`1`/`1` cycles | `8`, `16`, `32`, `64` B/cycle (1D sweep) | Matches a 128-bit (`16 B`) on-die bus at 1 GHz (`16 GB/s`) with 1-cycle stage latencies, identical to [mixed-ddr4.json](mixed-ddr4.json). | Preserves an equal-resource monolithic baseline so added delay/congestion isolates the D2D link rather than crossbar differences. |
| `interconnect.flow_control` | `"none"` | Reserved: `"credit"` | Standard chiplet fabrics (UCIe, BoW, Infinity Fabric, RapidChiplet/BookSim2) use credit-based flow control to prevent retry storms and head-of-line blocking under bursty load; gem5 D2D studies (MUG5, Li et al., *ASICON 2023*; DICE, *arXiv:2607.24221*) show how boundary retries and backpressure cascade into end-to-end tail latency. | `"none"` explicitly models the no-credit naive baseline (Goal 3b) to quantify stalls and DSP/MCU p95 latency spikes that motivate adding credits next. |

### Bandwidth regime coverage in Suite C

With `"interconnect.link_bandwidth": ["4GiB/s", "8GiB/s", "16GiB/s", "32GiB/s"]`, [chiplet-naive-grid-search.json](chiplet-naive-grid-search.json) spans all three operating regimes across our memory targets:
- **Sub-DDR4 link-bottlenecked (`4GiB/s`, `8GiB/s`):** isolates severe serialization and queue-backpressure stalls under both DDR4 and HBM2.
- **DDR4-matched / UCIe-S x16 @ 8 GT/s (`16GiB/s`, ~17.2 GB/s):** near single-channel DDR4-2400 peak (`19.2 GB/s`), still constraining 1-channel HBM2-2000 (`32 GB/s`).
- **HBM2-unthrottled / UCIe-S x16 @ 16 GT/s (`32GiB/s`, ~34.4 GB/s):** clears the 1-channel HBM2-2000 peak (`~29.8 GiB/s`) so queue-depth stalls can be separated from link-bandwidth saturation.

### Suite C multi-metric & exact Pareto-front analysis

Running `experiments.py plot-summary --suite experiments/cases/chiplet-naive-grid-search.json --results-root <DIR> --output <OUT>` evaluates all `64` chiplet configurations (`4 bandwidths × 4 req_queue_size × 4 resp_queue_size`) plus the monolithic `xbar` reference in each `(workload, memory)` slice and computes **exact Pareto dominance** (design $A$ strictly dominates $B$ iff $A$ is at least as good on every objective and strictly better on at least one). Generated outputs:

1. **Per-slice 2×2 Exact Pareto Dashboards (`suite_c_pareto_<workload>_<memory>.{svg,png}`):**
   - Aggregate throughput (↑) vs. **DSP p95 read latency** (↓), with monolithic `xbar` reference diamond
   - Aggregate throughput (↑) vs. **MCU p95 read latency** (↓), with monolithic `xbar` reference diamond
   - Aggregate throughput (↑) vs. **Total link buffer slots** (`req_queue_size + resp_queue_size`, ↓)
   - Aggregate throughput (↑) vs. **Total link queue stalls** (`req_queue_full_stalls + resp_queue_full_stalls`, ↓)
   - Dominated points are faded; exact non-dominated frontier points are connected and annotated with `(bandwidth, req/resp)`.
2. **Cross-Slice Pareto Overview (`suite_c_pareto_overview.{svg,png}`):** side-by-side grid of all `(workload × memory)` throughput-vs-DSP-p95 Pareto fronts.
3. **Request vs. Response Queue Asymmetry (`suite_c_queue_asymmetry_<workload>_<memory>.{svg,png}`):** 2D `req_queue_size × resp_queue_size` views of throughput, DSP p95 latency, and queue stalls at `16GiB/s`.
4. **No-Credit Congestion Scaling (`suite_c_congestion_<workload>_<memory>.{svg,png}`):** queue stalls, retries, DSP/MCU p95 latency, and throughput vs. queue depth across all four bandwidth tiers.
5. **Wall-Clock Simulation Runtime (`suite_c_wall_seconds.{svg,png}`):** mean host runtime per slice.
6. **Exact Pareto Frontier Tables (`suite_c_pareto_frontier.csv` & `.json`):** every non-dominated design across all 2D frontiers plus the **4D joint Pareto front** (`+aggregate_throughput`, `-dsp_p95_read_ns`, `-mcu_p95_read_ns`, `-total_queue_slots`), including exact strict domination counts (`dominates_*`).

## References

1. **UCIe Consortium / D. Das Sharma et al.**, *Universal Chiplet Interconnect Express (UCIe) Specification Rev. 1.1*, 2023 (and D. Das Sharma et al., "Universal Chiplet Interconnect Express (UCIe): An Open Industry Standard for Innovations With Chiplets at Package Level," *IEEE TCPMT*, 2022).
2. **R. Farjadrad and B. Vinnakota**, "A Bunch-of-Wires (BoW) Interface for Interchiplet Communication," *IEEE Micro*, vol. 40, no. 1, pp. 15–24, 2020, `doi:10.1109/MM.2019.2950352` (also *IEEE HOTI*, 2019, `doi:10.1109/HOTI.2019.00020`; and **OCP ODSA** *Bunch of Wires (BoW) PHY Specification*, `< 2–4 ns` standard PHY latency, `< 15 ns` with FEC).
3. **Y. S. Shao et al.**, "Simba: Scaling Deep-Learning Inference with Multi-Chip-Module-Based Architecture," *Proc. IEEE/ACM MICRO*, 2019 (`100 GB/s` chiplet GRS aggregate bandwidth, `20 ns/hop` baseline NoP latency).
4. **P. Vivet et al.**, "IntAct: A 96-Core Processor with Six Chiplets 3D-Stacked on an Active Interposer with Distributed Interconnects and Integrated Power Management," *IEEE ISSCC*, 2020 / *IEEE JSSC*, 2021 (`0.6 ns/mm` active-interposer link latency).
5. **A. Kannan, N. Enright Jerger, and G. H. Loh**, "Enabling Interposer-based Disintegration of Multi-core Processors," *Proc. IEEE/ACM MICRO*, 2015 (`3–4` cycle tolerable domain-crossing FIFO latency).
6. **S. Naffziger et al.**, "AMD Chiplet Architecture for High-Performance Server and Desktop Products," *IEEE ISSCC*, 2020, and **S. D. Naffziger et al.**, "Pioneering Chiplet Technology and Design for the AMD EPYC™ and Ryzen™ Processor Families," *Proc. ACM/IEEE ISCA*, pp. 57–70, 2021, `doi:10.1109/ISCA52012.2021.00014` (CCD-to-IOD Infinity Fabric on-package architecture, `≥ 2` FCLK cycle switch hops, and cross-die latency).
7. **P. Iff, B. Bruggmann, M. Besta, L. Benini, and T. Hoefler**, "RapidChiplet: A Toolchain for Rapid Design Space Exploration of Inter-Chiplet Interconnects," *Proc. ACM Computing Frontiers (CF '25)*, 2025, `doi:10.1145/3719276.3725170` (D2D link modeling and BookSim2 8-flit VC buffer baselines).
8. **H. Jun et al.**, "HBM (High Bandwidth Memory) DRAM Technology and Architecture," *Proc. IEEE International Memory Workshop (IMW)*, 2017, `doi:10.1109/IMW.2017.7939084` (and JEDEC **JESD235A** HBM2 / **JESD79-4** DDR4 specifications: 2 × 64-bit pseudo-channels per HBM2 channel at 2 GT/s = `32 GB/s` peak; single-channel DDR4-2400 = `19.2 GB/s` peak).
9. **S. Bharadwaj, J. Yin, B. M. Beckmann, and T. Krishna**, "Kite: A Family of Heterogeneous Interposer Topologies Enabled via Accurate Interconnect Modeling," *Proc. ACM/IEEE DAC*, 2020, `doi:10.1109/DAC18072.2020.9218539` (HeteroGarnet / gem5 Garnet 3.0 modeling of D2D serialization, variable bandwidth, crossing latency, and die-edge buffer tradeoffs).
10. **J. Yin, Z. Lin, O. Kayiran, M. Poremba, M. S. B. Altaf, N. Enright Jerger, and G. H. Loh**, "Modular Routing Design for Chiplet-Based Systems," *Proc. ACM/IEEE ISCA*, 2018, `doi:10.1109/ISCA.2018.00066` (decoupled intra-chiplet networks and inter-chiplet boundary interfaces).
11. **X. Li, Z. Dong, S. Li, S. Gao, J.-F. Jiang, G.-H. He, and Z.-G. Mao**, "MUG5: Modeling of Universal Chiplet Interconnect Express (UCIe) Standard Based on gem5," *Proc. IEEE ASICON*, 2023, `doi:10.1109/ASICON58565.2023.10396422` (event-driven UCIe link and retry modeling inside gem5).
12. **DICE**, "DICE: Detailed Inter-Chiplet End-to-End PHY Modeling for Accurate Chiplet Simulation," *arXiv:2607.24221*, 2026 (gem5 modeling of D2D retransmissions, boundary backpressure, and cascading tail latency).
