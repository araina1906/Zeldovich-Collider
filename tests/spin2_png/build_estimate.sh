#!/bin/bash
# Extra Kernel_MPI builds planned with FFTW_ESTIMATE, for the byte-identity tests (T1, T5).
#
# Production Kernel_MPI plans with FFTW_MEASURE and no wisdom, so the FFT algorithm is picked by
# timing and two runs of the same binary on the same input can differ at the rounding level.
# FFTW_ESTIMATE picks plans without timing, so the base build (91d4139) and the spin2 build run the
# same FFT code and any bit difference comes from the kernel arithmetic itself.
#
#   bash build_estimate.sh      -> <repo>/build/kest_{single,double}/src/Kernel_MPI for both repos
set -eo pipefail
set +u
module load frameworks
module load fftw/3.3.10
set -u
unset FFTW_ROOT
export PATH="/home/helenshao/.local/aurora/frameworks/2026.1.0/bin:${PATH}"
# Same options as PNG_noise/png_noise_build.sh, plus the planner override
COMMON=(-Dproduction_mode=true -Dparticle_output_mode=3 -Dskip_file_write=1 -Dparallelize_z_loop=1
        -Ddebug_prints=false -Ddebug_rng_consistency=false -Ddebug_rng_skip=false -Duse_fftw_wisdom=true
        "-Dextra_cpp_args=-DDUMP_GAUSSIAN_D=1,-g,-DFFTW_PLANNER_FLAGS=FFTW_ESTIMATE")
for repo in /home/helenshao/InitialConditions/Zeldovich-PNG-charlie-aniso2 \
            /home/helenshao/InitialConditions/Zeldovich-PNG-charlie-base; do
  for prec in single double; do
    b=$repo/build/kest_$prec
    dbl=$([[ $prec == double ]] && echo true || echo false)
    if [[ -f $b/meson-private/coredata.dat ]]; then
      meson setup "$b" "$repo" "${COMMON[@]}" -Ddouble_precision=$dbl --reconfigure > "$b.setup.log" 2>&1
    else
      meson setup "$b" "$repo" "${COMMON[@]}" -Ddouble_precision=$dbl > "$b.setup.log" 2>&1
    fi
    meson compile -C "$b" src/Kernel_MPI > "$b.compile.log" 2>&1 || { tail -30 "$b.compile.log"; exit 1; }
    echo "built $b/src/Kernel_MPI"
  done
done
