# gem5 development setup

Use the pinned gem5 revision for reproducible builds. From the directory
containing `RAPAF/`, create the sibling checkout:

```sh
git clone --filter=blob:none --no-checkout https://github.com/gem5/gem5.git gem5 &&
  git -C gem5 checkout --detach f5c5a6e390f55dd5984977815bf9d0bd05da6945
```

## Host prerequisites

- Git and `rsync` for checking and syncing the checkout.
- A C++ compiler and SDK on macOS (Xcode Command Line Tools), or GCC/Clang and
  development headers on Linux.
- Python 3 with development headers and `python3-config`, SCons 4, GNU `m4`,
  and zlib development headers. The macOS SDK supplies zlib.

For example, with Homebrew Python 3.13 installed on macOS, run these commands
from the directory containing `RAPAF/`:

```sh
python3.13 -m venv gem5-venv
. gem5-venv/bin/activate
python -m pip install 'scons>=4,<5'
export PYTHON_CONFIG="$(command -v python3.13-config)"
```

From `RAPAF/`, build and run the existing crossbar smoke check:

```sh
./tools/sync_to_gem5.sh --build --smoke
```

The script uses `build/Garnet_standalone/gem5.opt` on macOS and
`build/ALL/gem5.opt` on Linux. The build defaults to two parallel jobs. Set
`GEM5_JOBS` to change the limit. Set `GEM5_ROOT` if your checkout is elsewhere.

The `Garnet_standalone` binary also supports the upstream Ruby synthetic traffic
example. To run the separate Garnet smoke test, use `tools/run_garnet_smoke.sh`
with that binary built in the gem5 checkout.
