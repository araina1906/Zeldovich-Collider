#!/bin/bash
# One run of the spin2_PNG test box: Abacus z = 2 particles -> HDF5 snapshot -> Rockstar halo catalogue.
#   rockstar_one.sh TAG        TAG = fnl0 | p300 | m300
# Runs on one node (called by run_rockstar.pbs, one node per run). Rockstar is run in its parallel mode
# with every process on this node: NUM_WRITERS analysis processes, forked from one client.
set -eo pipefail
TAG=$1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-$HOME/.venvs/corrfunc/bin/python}
ROCK=${ROCK:-/flare/Abacus/helenshao/ICs/spin2_quijote_test/rockstar_src/rockstar/rockstar}
RUN=${RUNROOT:-/flare/Abacus/helenshao}/AbacusAurora_spin2test_quijote_ph5001_$TAG
WORK=${WORK:-/flare/Abacus/helenshao/ICs/spin2_quijote_test/rockstar}/$TAG
NW=${NUM_WRITERS:-64}                    # a cube number keeps the domains compact: 64 = 4 x 4 x 4
FORCE_RES=${FORCE_RES:-0.0586}           # Plummer softening at z = 2, comoving Mpc/h: (L/N)/40 x (1 + z)
[[ -x $ROCK ]] || { echo "no Rockstar binary at $ROCK: run build_rockstar.sh first"; exit 1; }
mkdir -p "$WORK/snap" "$WORK/out"
cd "$WORK"

if [[ ! -f snap/DONE ]]; then
  echo "=== $(date) $TAG: converting $RUN"
  "$PY" "$HERE/abacus_to_rockstar.py" "$RUN" "$WORK/snap" | tee convert.log
  touch snap/DONE
fi
NBLOCK=$(sed -n 's/^NBLOCK=\([0-9]*\).*/\1/p' convert.log)

cat > rockstar.cfg <<EOF
FILE_FORMAT = "AREPO"
AREPO_LENGTH_CONVERSION = 1
AREPO_MASS_CONVERSION = 1e+10
FORCE_RES = $FORCE_RES
MASS_DEFINITION = "vir"
PARALLEL_IO = 1
PERIODIC = 1
INBASE = "$WORK/snap"
FILENAME = "snap_<snap>.<block>.hdf5"
STARTING_SNAP = 0
NUM_SNAPS = 1
NUM_BLOCKS = $NBLOCK
NUM_WRITERS = $NW
FORK_READERS_FROM_WRITERS = 1
FORK_PROCESSORS_PER_MACHINE = $NW
OUTBASE = "$WORK/out"
OUTPUT_FORMAT = "ASCII"
EOF

echo "=== $(date) $TAG: Rockstar, $NBLOCK blocks, $NW writers"
rm -f out/auto-rockstar.cfg
"$ROCK" -c rockstar.cfg > server.log 2>&1 &
server=$!
for ((i = 0; i < 300; i++)); do [[ -f out/auto-rockstar.cfg ]] && break; sleep 1; done
[[ -f out/auto-rockstar.cfg ]] || { echo "Rockstar server did not start"; tail -20 server.log; exit 1; }
"$ROCK" -c out/auto-rockstar.cfg > client.log 2>&1
wait $server
ls out | head
nh=$(cat out/out_0.list 2>/dev/null | grep -vc '^#' || true)
echo "=== $(date) $TAG: done, $nh halos in out_0.list"
