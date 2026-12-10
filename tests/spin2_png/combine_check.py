"""T8: PNG_Combine output for spin2_PNG.

PNG_Combine writes W_f = s phi_G + f s K, with s = (5/3)/sqrt(P_prim) (0 on masked modes). Checks:
  (a) phi_spin2_PNG_fNL0 is byte-identical to phi_local_fNL0 (both are s phi_G);
  (b) (W_+f + W_-f)/2 = W_0                      (the even part is the Gaussian field);
  (c) (W_+f - W_-f)/(2f) = s K = (W_0 / phi_G) K (the odd part is f s K_spin2, mode by mode).

  python3 combine_check.py NOISE_DIR [F=300]
"""
import filecmp, os, sys
import numpy as np


def detect(path):
    sz = os.path.getsize(path)
    for b, dt in ((8, np.complex64), (16, np.complex128)):
        n = int(round((sz / b) ** 0.5))
        if n * n * b == sz:
            return n, dt
    raise SystemExit(path)


def main():
    d = sys.argv[1]
    f = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
    fs = str(int(f)) if f == int(f) else repr(f)
    N, dt = detect(f"{d}/Phi_gaussian_y.0")
    eps = np.finfo(dt).eps
    same0 = 0; e_even = 0.0; e_odd = 0.0; scale = 0.0; scale_odd = 0.0
    for y in range(N // 2 + 1):
        rd = lambda stem: np.fromfile(f"{d}/{stem}_y.{y}", detect(f"{d}/{stem}_y.{y}")[1]).astype(np.complex128)
        same0 += filecmp.cmp(f"{d}/phi_spin2_PNG_fNL0_divided_y.{y}", f"{d}/phi_local_fNL0_divided_y.{y}", shallow=False)
        Wp, Wm, W0 = rd(f"phi_spin2_PNG_fNL{fs}_divided"), rd(f"phi_spin2_PNG_fNL-{fs}_divided"), rd("phi_spin2_PNG_fNL0_divided")
        phi, K = rd("Phi_gaussian"), rd("kernel_spin2_PNG")
        e_even = max(e_even, float(np.max(np.abs(0.5 * (Wp + Wm) - W0))))
        use = np.abs(phi) > 0
        sK = np.zeros_like(K)
        sK[use] = W0[use] / phi[use] * K[use]
        odd = (Wp - Wm) / (2 * f)
        e_odd = max(e_odd, float(np.max(np.abs(odd - sK))))
        scale = max(scale, float(np.max(np.abs(W0))))
        scale_odd = max(scale_odd, float(np.max(np.abs(sK))))
    planes = N // 2 + 1
    # float32 outputs: each W is rounded to ~eps |W|; the odd part divides that by 2f
    tol_even, tol_odd = 4 * eps * scale * (1 + f * scale_odd / scale), 4 * eps * (scale + f * scale_odd) / f
    ok = (same0 == planes) and e_even <= tol_even and e_odd <= tol_odd
    print(f"(a) fNL0 spin2 vs local: {same0}/{planes} planes byte-identical")
    print(f"(b) max|(W+ + W-)/2 - W0| = {e_even:.3e}   (max|W0| {scale:.3e}, rounding bound {tol_even:.2e})")
    print(f"(c) max|(W+ - W-)/(2f) - s K| = {e_odd:.3e}   (max|s K| {scale_odd:.3e}, rounding bound {tol_odd:.2e})")
    print("T8 combine:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
