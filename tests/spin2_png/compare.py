"""Compare two sets of PNG slice files (<stem>_y.<y>, y = 0..N/2) plane by plane.

  python3 compare.py DIR_A DIR_B STEM [STEM_B] [--tol REL]

Prints how many planes are byte-identical, the max |A - B| and that difference relative to
the rms of A (all modes). float32 / float64 files are detected from the size, as in
src/utils/png_slice_io.c. Exit status 0 if every plane is identical or the relative difference
is below --tol (default: 0, i.e. byte-identical required).
"""
import argparse, filecmp, os, sys
import numpy as np


def read(path, nvals):
    sz = os.path.getsize(path)
    dt = {8 * nvals: np.complex64, 16 * nvals: np.complex128}.get(sz)
    if dt is None:
        raise SystemExit(f"{path}: size {sz} is not N*N complex64/complex128")
    return np.fromfile(path, dt).astype(np.complex128)


def detect_N(path):
    sz = os.path.getsize(path)
    for b in (8, 16):
        n = int(round((sz / b) ** 0.5))
        if n * n * b == sz:
            return n
    raise SystemExit(f"{path}: cannot infer N")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("stem"); ap.add_argument("stem_b", nargs="?")
    ap.add_argument("--tol", type=float, default=0.0)
    args = ap.parse_args()
    stem_b = args.stem_b or args.stem
    N = detect_N(f"{args.a}/{args.stem}_y.0")
    nvals = N * N
    same = 0; dmax = 0.0; ss = 0.0; cnt = 0
    for y in range(N // 2 + 1):
        pa, pb = f"{args.a}/{args.stem}_y.{y}", f"{args.b}/{stem_b}_y.{y}"
        if filecmp.cmp(pa, pb, shallow=False):
            same += 1
            A = read(pa, nvals)
        else:
            A, B = read(pa, nvals), read(pb, nvals)
            dmax = max(dmax, float(np.max(np.abs(A - B))))
        ss += float(np.sum(np.abs(A) ** 2)); cnt += A.size
    rms = (ss / cnt) ** 0.5
    rel = dmax / rms if rms > 0 else float("inf")
    planes = N // 2 + 1
    ok = same == planes or rel <= args.tol
    print(f"{'PASS' if ok else 'FAIL'}  {args.stem:>14s}: {same}/{planes} planes byte-identical; "
          f"max|A-B| = {dmax:.3e}, rms(A) = {rms:.3e}, relative {rel:.3e} (tol {args.tol:g})  "
          f"[{os.path.basename(os.path.normpath(args.a))} vs {os.path.basename(os.path.normpath(args.b))}]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
