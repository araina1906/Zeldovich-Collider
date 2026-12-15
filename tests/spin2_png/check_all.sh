#!/bin/bash
# Run every spin2_PNG comparison on the data written by run_tests.pbs (login node, a few minutes).
#   bash check_all.sh     -> one PASS/FAIL line per test; full output in logs/check_*.log; exit 1 if any fails
# Tests (plan: PNG_noise/aniso2_implementation_plan.md, section 4):
#   T1  isotropic kernels and Phi_gaussian unchanged by the new code (byte-identical to the base build
#       with FFTW_ESTIMATE plans; rounding-level with the production FFTW_MEASURE plans)
#   T2  production spin2_PNG kernel == independent numpy Eq. 10 (all nine Phi_ij) on the padded grid
#   T3  paired SUMSQ passes (production) == six direct single-component passes
#   T4  independent of rank count / NumZRanks / KernelPadM
#   T5  independent of KernelPowerSpecK (byte-identical with FFTW_ESTIMATE plans)
#   T6  plane-wave input: K at k_i +- k_j and 2k_i matches 2 L_2(mu) a_i a_j analytically
#   T7  brute-force sum_k1 L_2(mu) phi(k1) phi(k-k1) at sample modes, and the squeezed response R(mu) = L_2(mu)
#   T8  PNG_Combine: fNL0 == local fNL0, (W+ + W-)/2 = W0, (W+ - W-)/(2f) = s K
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/flare/Abacus/helenshao/PNG_test_noise/spin2
PY=${PY:-python3}
fail=0; mkdir -p logs
run() { # name cmd...
  local name=$1; shift
  if "$@" > "logs/check_$name.log" 2>&1; then echo "PASS  $name"; else echo "FAIL  $name   (logs/check_$name.log)"; fail=1; fi
  grep -hE '^(PASS|FAIL)|-> |^T[0-9]|^\([abc]\)|chi2|max \|K - sum' "logs/check_$name.log" | sed 's/^/        /'
}
D128=$ROOT/s2t64_L1000_N128_seed12345
D256=$ROOT/s2t64_L1000_N256_seed12345
S256=$ROOT/s2t32_L1000_N256_seed12345
B256=$ROOT/s2base_L1000_N256_seed12345

# T1: base build vs spin2 build, isotropic shapes. Byte-identity needs reproducible FFT plans, so it
# uses the FFTW_ESTIMATE builds (est_*; build_estimate.sh, STAGE=estimate). The production
# (FFTW_MEASURE) kernels are compared too, at rounding level, as a check on the real binaries.
t1() { local d s rc=0
  for d in "$D128" "$D256" "$S256"; do
    for s in local equil orthoCMB orthoLSS; do $PY compare.py "$d/var/est_base_iso" "$d/var/est_new_iso" "kernel_$s" || rc=1; done
  done
  $PY compare.py "$B256" "$S256" Phi_gaussian || rc=1
  return $rc; }
t1_measure() { local d s rc=0
  # float64 only: in float32 the equil/ortho kernels at |n| = 1 carry a large rounding error (present
  # in the base build too), so two MEASURE plans can differ there by more than any useful tolerance
  for d in "$D128" "$D256"; do
    # Two FFTW_MEASURE runs may use different FFT plans, so this is rounding noise times each
    # shape's cancellation at |n| = 1. orthoLSS amplifies rounding by ~5e6 there (the factor
    # that gives its ~30% float32 error), so in float64 it can differ by several 1e-9; seen:
    # 7.5e-11 in one pair of runs and 4.6e-9 in another. The strict comparison is the bitwise test above.
    for s in local equil orthoCMB; do $PY compare.py "$d/var/base_iso" "$d" "kernel_$s" --tol 1e-9 || rc=1; done
    $PY compare.py "$d/var/base_iso" "$d" kernel_orthoLSS --tol 1e-7 || rc=1
  done
  return $rc; }
run T1_isotropic_unchanged_bitwise t1
run T1_isotropic_unchanged_measure t1_measure

# T2: numpy reference (double: 1e-12, single: 2e-4)
run T2_numpy_N128_double $PY numpy_reference.py "$D128"
run T2_numpy_N256_double $PY numpy_reference.py "$D256"
run T2_numpy_N256_single $PY numpy_reference.py "$S256"

# T3-T4: kernel variants vs the production kernel in the dump dir (all MEASURE builds; rounding level)
# T5 + rerun determinism: FFTW_ESTIMATE runs, byte-identical required
variants() { # dir tol
  local d=$1 tol=$2 rc=0 v
  $PY compare.py "$d" "$d/var/direct" kernel_spin2_PNG --tol "$tol" || rc=1           # T3
  for v in r1z1 r4z1 r16z1 r16z2 r16z4 pad2N psk; do                                      # T4 (+ T5 at rounding level)
    $PY compare.py "$d" "$d/var/$v" kernel_spin2_PNG --tol "$tol" || rc=1
  done
  $PY compare.py "$d/var/est_s2" "$d/var/est_s2_again" kernel_spin2_PNG || rc=1           # same run twice
  $PY compare.py "$d/var/est_s2" "$d/var/est_psk" kernel_spin2_PNG || rc=1                # T5: bitwise
  return $rc; }
run T3-5_variants_N128_double variants "$D128" 1e-12
run T3-5_variants_N256_double variants "$D256" 1e-12
run T3-5_variants_N256_single variants "$S256" 2e-4     # float32: see numpy_reference.py tol comment

# T6: plane waves (production paired passes and direct passes)
run T6_planewave_paired $PY planewave.py check "$ROOT/planewave_N64" "$ROOT/planewave_N64/var/pw"
run T6_planewave_direct $PY planewave.py check "$ROOT/planewave_N64" "$ROOT/planewave_N64/var/pw_direct"

# T7: brute-force mode sum + squeezed response (no T_ab, no FFT)
run T7_squeezed_N128_double $PY squeezed_check.py "$D128"

# T8: PNG_Combine
run T8_combine_double $PY combine_check.py "$D256" 300
run T8_combine_single $PY combine_check.py "$S256" 300

echo; [[ $fail == 0 ]] && echo "ALL TESTS PASS" || echo "SOME TESTS FAILED"
exit $fail
