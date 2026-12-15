#!/bin/bash
# T9: standalone build of the IC generator that Abacus embeds (zeldovich_mpi), from the source tree
# of the production Abacus code 25e7b5d9 (~/abacus-store/<hash>/subprojects/zeldovich_mpi), so the
# test reads the spin2_PNG white noise with the same reader (ZD_WhiteNoise, ZD_WhiteNoiseLayout) as
# the production sims. The build is out of tree; nothing is written into the store.
#
#   bash build_abacus_zmpi.sh        -> $BUILD/src/Zeldovich_MPI, $BUILD/src/wisdom_rank0
set -eo pipefail
CODE=${CODE:-25e7b5d9b4044456c549a4f695dfe2839ed93f45}
SRC=/home/helenshao/abacus-store/$CODE/subprojects/zeldovich_mpi
BUILD=${BUILD:-/flare/Abacus/helenshao/PNG_test_noise/spin2/abacus_ic/build_zmpi_${CODE:0:8}}
set +u
module load frameworks
module load fftw/3.3.10
set -u
unset FFTW_ROOT
export PATH="/home/helenshao/.local/aurora/frameworks/2026.1.0/bin:${PATH}"
[[ -f $SRC/meson.build ]] || { echo "no source at $SRC" >&2; exit 1; }
mkdir -p "$(dirname "$BUILD")"
# Options of the source tree's own meson_build_zmpi.sh, with FFTW (as the PNG noise builds use)
OPTS=(-Dproduction_mode=true -Dparticle_output_mode=4 -Dskip_file_write=0 -Dparallelize_z_loop=1
      -Ddebug_prints=false -Ddebug_rng_consistency=false -Ddebug_rng_skip=false
      -Duse_fftw_wisdom=true -Dfft=fftw -Dextra_cpp_args=-g)
if [[ -f $BUILD/meson-private/coredata.dat ]]; then
  meson setup "$BUILD" "$SRC" "${OPTS[@]}" --reconfigure > "$BUILD.setup.log" 2>&1
else
  meson setup "$BUILD" "$SRC" "${OPTS[@]}" > "$BUILD.setup.log" 2>&1 || { tail -30 "$BUILD.setup.log"; exit 1; }
fi
meson compile -C "$BUILD" > "$BUILD.compile.log" 2>&1 || { tail -30 "$BUILD.compile.log"; exit 1; }
ls -la "$BUILD/src/Zeldovich_MPI" "$BUILD/src/wisdom_rank0"
echo "built from $SRC"
