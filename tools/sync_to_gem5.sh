#!/bin/sh

set -eu

usage() {
    cat <<'EOF'
Usage: tools/sync_to_gem5.sh [--build] [--smoke]

Sync RAPAF into the pinned gem5 checkout. Use --build to run an incremental
SCons build and --smoke to verify the SimpleMemory crossbar with that binary.

GEM5_ROOT      gem5 checkout (default: a sibling of RAPAF named gem5)
GEM5_JOBS      parallel build jobs (default: 2)
PYTHON_CONFIG  optional Python config utility passed to gem5's build
EOF
}

fail() {
    printf 'error: %s\n' "$1" >&2
    exit 1
}

build=false
smoke=false
for option do
    case "$option" in
        --build) build=true ;;
        --smoke) smoke=true ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown option: $option (see --help)" ;;
    esac
done

rapaf_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gem5_root=${GEM5_ROOT:-"$rapaf_root/../gem5"}
pinned_revision=f5c5a6e390f55dd5984977815bf9d0bd05da6945

[ -f "$gem5_root/SConstruct" ] || fail "gem5 checkout not found at $gem5_root; set GEM5_ROOT to its root"
gem5_root=$(CDPATH= cd -- "$gem5_root" && pwd)
revision=$(git -C "$gem5_root" rev-parse --verify HEAD 2>/dev/null) ||
    fail "could not read the gem5 git revision at $gem5_root"
[ "$revision" = "$pinned_revision" ] ||
    fail "gem5 is at $revision; expected $pinned_revision"

if "$build" || "$smoke"; then
    case "$(uname -s)" in
        Darwin) target=build/Garnet_standalone/gem5.opt ;;
        Linux) target=build/ALL/gem5.opt ;;
        *) fail 'building and running gem5 is supported on macOS and Linux' ;;
    esac
fi

if "$build"; then
    command -v scons >/dev/null 2>&1 || fail 'SCons not found; activate the environment that provides it'
    jobs=${GEM5_JOBS:-2}
    case "$jobs" in
        *[!0-9]*) fail 'GEM5_JOBS must be a positive integer' ;;
    esac
    case "$jobs" in
        *[1-9]*) ;;
        *) fail 'GEM5_JOBS must be a positive integer' ;;
    esac
elif "$smoke"; then
    [ -x "$gem5_root/$target" ] || fail "gem5 binary not found at $gem5_root/$target; run with --build"
fi

mkdir -p "$gem5_root/src/configuration" "$gem5_root/configs/heterogeneous_architecture" \
    "$gem5_root/tests/heterogeneous_architecture"
rsync -a "$rapaf_root/src/configuration/" "$gem5_root/src/configuration/"
rsync -a "$rapaf_root/src/experiments/heterogeneous_architecture/" "$gem5_root/configs/heterogeneous_architecture/"
rsync -a "$rapaf_root/tests/heterogeneous_architecture/" "$gem5_root/tests/heterogeneous_architecture/"
printf 'Synced RAPAF into %s\n' "$gem5_root"

if "$build"; then
    set -- -j "$jobs" "$target"
    if [ -n "${PYTHON_CONFIG:-}" ]; then
        set -- "$@" "PYTHON_CONFIG=$PYTHON_CONFIG"
    fi
    printf 'Building %s\n' "$target"
    (cd "$gem5_root" && scons "$@")
fi

if "$smoke"; then
    python3 "$gem5_root/tests/heterogeneous_architecture/run_acceptance.py" \
        --gem5 "$gem5_root/$target" --smoke
    printf 'SimpleMemory crossbar smoke passed\n'
fi
