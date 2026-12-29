# RISC-V Architecture Performance Project

This repository contains a custom gem5 memory-traffic extension for the
capstone project. It intentionally does not vendor the full gem5 source tree.

The extension separates workload definitions from hardware initiators.
Configuration A runs DSP, NPU, and MCU timing traffic together; AI-kernel
workloads are issued by the NPU while DSP and MCU model supporting transfer,
signal, and control traffic. Interconnects and gem5 memory targets are selected
independently.

## Repository layout

```text
src/configuration/configurationA/                  DSP/NPU/MCU gem5 SimObjects
src/experiments/heterogeneous_architecture/        Run configuration and workload models
src/experiments/experiments.py                     Sweep and report driver
tests/heterogeneous_architecture/                  End-to-end acceptance tests
docs/                                             Project behavior and research notes
docs/scheduler/README.md                          Unified modular scheduler & Qwen SLM guide
experiments/                                      Local results and experiment manifests
patches/                                          Optional project-specific gem5 patches
```

## Use with gem5

Set up the pinned gem5 checkout and build dependencies using the
[gem5 setup guide](GEM5_SETUP.md). From `RAPAF/`, sync the extension, build it,
and verify the SimpleMemory crossbar:

```sh
./tools/sync_to_gem5.sh --build --smoke
```

The script defaults to a sibling `../gem5` checkout. Set `GEM5_ROOT` to use a
different path. Run it without flags to refresh the sources, or use `--smoke`
with an existing binary. Make source edits in RAPAF and keep the synced copies
and generated run files out of the gem5 repository history.

The following commands use the macOS build. On Linux, set `gem5_binary` to
`../gem5/build/ALL/gem5.opt` instead.

```sh
gem5_binary=../gem5/build/Garnet_standalone/gem5.opt
```

Run an AI-kernel workload through Configuration A:

```sh
"$gem5_binary" --outdir=out/attention-ddr4 \
  src/experiments/heterogeneous_architecture/run_dsp.py \
  --workload=ai_kernel --kernel=attention \
  --configuration=config_a --connection=xbar --memory=ddr4
```

Run the acceptance suite:

```sh
python3 tests/heterogeneous_architecture/run_acceptance.py \
  --gem5 "$gem5_binary"
```

Generated builds, logs, statistics, caches, and simulation outputs are
excluded by `.gitignore`.
