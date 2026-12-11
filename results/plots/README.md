# Adaptive Outstanding Result Boards (Module 4)

Generated via `src/experiments/excalidraw_graphs.py spec` from real `gem5.opt` (sha256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`) runs in `/tmp/rapaf-val-adaptive-grid`, `/tmp/rapaf-val-adaptive-signals`, `/tmp/rapaf-val-adaptive-simple`, and `/tmp/rapaf-val-adaptive-ddr4`.
Includes NPU throughput, chiplet link request-queue stalls, AIMD/Hysteresis controller activity, feedback-signal comparisons (`sweep.csv`, `signals.csv`), and bit-for-bit reference parity (`parity.csv`).
Caveat: DSP and MCU `p95_read` latencies were identical across all grid policies because both latency-sensitive initiators finished while the NPU was still in its initialization phase; therefore, adaptive tail-latency benefit is NOT shown by this study—only NPU throughput and link-stall effects are demonstrated.
