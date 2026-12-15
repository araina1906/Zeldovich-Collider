#!/bin/bash
# Build Rockstar (https://bitbucket.org/gfcstanford/rockstar) with HDF5 support, for run_rockstar.pbs.
# The source was cloned on 2026-12-15 into $SRC; run this once on a login node.
set -eo pipefail
SRC=${SRC:-/flare/Abacus/helenshao/ICs/spin2_quijote_test/rockstar_src/rockstar}
H5=${H5:-/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/hdf5-1.14.6-h7d6au5}
[[ -d $SRC ]] || git clone --depth 1 https://bitbucket.org/gfcstanford/rockstar.git "$SRC"
make -C "$SRC" with_hdf5 CC=gcc \
  HDF5_FLAGS="-DH5_USE_16_API -DENABLE_HDF5 -I$H5/include -L$H5/lib -Wl,-rpath,$H5/lib -lhdf5"
ls -l "$SRC/rockstar"
