# Transaction integrity and simulation runtime

| Suite | Runs verified | Requests accepted | Requests completed | Total host time (s) | Total simulated time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A · Workload and memory](suite-a-analysis.md) | 15/15 | 2,126,160 | 2,126,160 | 16.77 | 15.88 |
| [B · NPU concurrency](suite-b-analysis.md) | 96/96 | 1,248,768 | 1,248,768 | 78.91 | 17.67 |
| [C · Chiplet link grid](suite-c-analysis.md) | 520/520 | 56,276,480 | 56,276,480 | 815.52 | 568.4 |

**PT-4 and PT-5.** Accepted and completed request counts matched in every run, and all three initiators passed data verification. Host time sums the elapsed gem5 subprocess time across runs. Simulated time sums gem5 ticks divided by the tick frequency across runs. Suite A uses the revised `OT = 8` sweep.
