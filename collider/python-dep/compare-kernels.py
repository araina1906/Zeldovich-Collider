"""Compare a run folder's files with a reference run's (same dump, same tables), file against file:
e.g. the C kernel against the Python one, one build or rank count against another. Run it from the run
folder (the one with run.par and png_slices/), or give --run.

    python compare-kernels.py --ref <ref folder> [--name collider_nu1.2]   the kernel, kernel_<name>_y.*
    python compare-kernels.py --ref <ref folder> --stem phi_collider_nu1.2_fNL500_divided
                                                                 any set png_slices/<stem>_y.*, e.g. the
                                                                 white noise from PNG_Combine
    [--run <run folder>]                                         default: the current folder

First checks that the two runs had the same inputs (Phi_gaussian slices byte for byte, the model's table
alpha and edges exactly; the table is the model's Collider_table in each folder's run.par). Sums run over the half-grid y = 0 ... N/2, planes 0 < y < N/2 counted twice
(for their mirror planes). Exit code 1 if a check fails.

Kernel (kernel_<name>, the default):
  - modes outside the band or on a Nyquist index: exactly zero in both files;
  - relative rms ||C - P|| / ||P||, best-fit factor s = sum C P* / sum |P|^2, the worst mode, and the
    relative rms per plane and per k bin.
  Both runs compute in single precision and write float32: expect ~1e-7. Pass: relative rms <= 1e-5.

White noise (phi_<name>_fNL<f>_divided = G + f s Q, G the Gaussian part, the same in both runs):
  - the modes PNG_Combine keeps are those where the f_NL = 0 set G (phi_*_fNL0_divided of this folder;
    any model's, since the kernel enters times 0) is non-zero; both files must be zero elsewhere;
  - f = 0: the two sets should be identical bit for bit (same dump, same PNG_Combine);
  - f != 0: the difference relative to the whole set, and relative to the non-Gaussian part P - G, which
    is only a few % of the whole (3% for nu = 1.2 at f = 500). Float32 rounding of the whole set alone is
    then ~1e-6 of the non-Gaussian part, on top of the kernels' ~1e-7. The best-fit factor of the
    non-Gaussian parts, s = sum (C - G)(P - G)* / sum |P - G|^2, tests f_NL, s(k) and the sign.
  Pass: relative to the whole <= 1e-6, relative to the non-Gaussian part <= 1e-4, |s - 1| <= 1e-5.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # zpng_io, in this folder (python-dep)
import zpng_io as zio

TOL = 1e-5                 # kernel: relative rms
TOL_WN_WHOLE = 1e-6        # white noise: relative to the whole set
TOL_WN_NG = 1e-4           # white noise: relative to the non-Gaussian part
TOL_WN_S = 1e-5            # white noise: best-fit factor of the non-Gaussian parts
WHITE_NOISE = re.compile(r"^phi_(?P<name>.+)_fNL(?P<f>[^_]+)_divided$")


def planes(folder, stem, N):
    return np.stack([zio.read_slice(os.path.join(folder, f"{stem}_y.{y}"), N) for y in range(N // 2 + 1)])


def norm(z, wy):
    return np.sqrt(np.sum(wy * np.abs(z)**2))


def table_for(run_dir, name):
    """The model's table (.npz) as the run file in run_dir names it (Collider_table), or None."""
    par = os.path.join(run_dir, "run.par")
    if not os.path.exists(par):
        return None
    p = zio.run_params(par)
    tables = p["Collider_table"] or []
    names = p["Collider_name"] or [f"collider_nu{zio.nu_tag(nu)}" for nu in (p["Collider_nu"] or [])]
    return tables[names.index(name)] if name in names and len(tables) == len(names) else None


def same_inputs(name, here_png, ref_png, here, ref, N):
    same_phi = all(open(os.path.join(here_png, f"Phi_gaussian_y.{y}"), "rb").read()
                   == open(os.path.join(ref_png, f"Phi_gaussian_y.{y}"), "rb").read() for y in range(N // 2 + 1))
    t, tr = table_for(here, name), table_for(ref, name)
    tname = os.path.basename(t) if t else f"of {name}"
    if t and tr and os.path.exists(t) and os.path.exists(tr):
        T, Tr = np.load(t), np.load(tr)
        same_table = np.array_equal(T["alpha"], Tr["alpha"]) and np.array_equal(T["edges"], Tr["edges"])
        edges = T["edges"]
    else:
        same_table, edges = None, None
    print(f"inputs: Phi_gaussian identical {same_phi}; table {tname} identical "
          f"{same_table if same_table is not None else '(not in both folders: not checked)'}")
    if not same_phi or same_table is False:
        print("  -> the two runs had different inputs: the comparison below is not meaningful")
    return same_phi and same_table is not False, edges


def compare_kernel(name, here_png, ref_png, N, box, edges, wy):
    if edges is None:
        sys.exit(f"no table for {name} (Collider_table in run.par) here and in the reference: "
                 "the kernel check needs its band")
    C = planes(here_png, f"kernel_{name}", N)
    P = planes(ref_png, f"kernel_{name}", N)
    h = N // 2
    f = np.where(np.arange(N) < h, np.arange(N), np.arange(N) - N) * (2 * np.pi / box)
    k = np.sqrt(f[None, :, None]**2 + f[None, None, :]**2 + f[:h + 1, None, None]**2)   # [y, z, x]
    kept = (k >= edges[0]) & (k < edges[-1])
    kept[:, h, :] = kept[:, :, h] = False
    kept[h] = False

    zeros_ok = not np.any(C[~kept]) and not np.any(P[~kept])
    d = C - P
    rms_P = np.sqrt(np.sum(wy * np.abs(P)**2) / np.sum(wy * kept))
    rel = norm(d, wy) / norm(P, wy)
    s = np.sum(wy * C * np.conj(P)) / np.sum(wy * np.abs(P)**2)
    iw = np.unravel_index(np.argmax(np.abs(d)), d.shape)
    lw = int(np.searchsorted(edges, k[iw], side="right") - 1)

    print(f"modes kept (in band, not Nyquist): {kept.sum()} of {kept.size} stored; "
          f"outside them both files exactly 0: {zeros_ok}")
    print(f"rms |P| over kept modes {rms_P:.4e}")
    print(f"relative rms ||C - P|| / ||P||  = {rel:.3e}")
    print(f"best-fit factor s = sum C P* / sum |P|^2 = {s.real:.10f} {s.imag:+.1e}i")
    if not np.any(d):
        print("worst mode: none, every stored value is identical")
    else:
        print(f"worst mode: |C - P| / rms|P| = {np.abs(d[iw]) / rms_P:.3e} at y = {iw[0]}, z = {iw[1]}, x = {iw[2]}, "
              f"|k| = {k[iw]:.4f} (bin {lw});\n            |P| there = {np.abs(P[iw]) / rms_P:.1f} rms, so relative to the mode itself "
              f"{np.abs(d[iw]) / np.abs(P[iw]):.2e}")

    per_y = np.sqrt(np.sum(np.abs(d)**2, axis=(1, 2)) / np.maximum(np.sum(np.abs(P)**2, axis=(1, 2)), 1e-300))
    ny = int(np.argmax(per_y[:h]))
    print(f"per plane: worst relative rms {per_y[ny]:.3e} at y = {ny}; median {np.median(per_y[:h]):.3e}")

    print("per k bin:  bin   k range            modes   rel rms")
    lb = np.searchsorted(edges, k, side="right") - 1
    for l in range(len(edges) - 1):
        m = kept & (lb == l)
        if m.any():
            r = np.sqrt(np.sum((wy * np.abs(d)**2)[m]) / np.sum((wy * np.abs(P)**2)[m]))
            print(f"            {l:3d}   [{edges[l]:.4f}, {edges[l + 1]:.4f})   {m.sum():6d}   {r:.2e}")

    ok = zeros_ok and rel <= TOL
    print(f"{'PASS' if ok else 'FAIL'}: relative rms {rel:.2e} (tolerance {TOL:g}), zeros {'right' if zeros_ok else 'WRONG'}")
    return ok


def gaussian_set(folder, name):
    """A phi_*_fNL0_divided set of folder (the model's own if there), or None."""
    own = f"phi_{name}_fNL0_divided"
    if os.path.exists(os.path.join(folder, own + "_y.0")):
        return own
    found = sorted(glob.glob(os.path.join(folder, "phi_*_fNL0_divided_y.0")))
    return os.path.basename(found[0])[:-len("_y.0")] if found else None


def compare_set(stem, name, fnl, here_png, ref_png, N, wy):
    C = planes(here_png, stem, N)
    P = planes(ref_png, stem, N)
    g_here, g_ref = gaussian_set(here_png, name), gaussian_set(ref_png, name)
    G = planes(here_png, g_here, N) if g_here else None
    if G is not None:
        kept = G != 0
        print(f"Gaussian part G: {g_here} (this folder); modes PNG_Combine keeps (G != 0): {kept.sum()} of {kept.size}")
    else:
        kept = (C != 0) | (P != 0)
        print("no phi_*_fNL0_divided set in this folder: kept modes = non-zero in either file; "
              "no non-Gaussian part to compare")
    zeros_ok = not np.any(C[~kept]) and not np.any(P[~kept])
    d = C - P
    differ = int(np.sum((C != P)))
    rel_whole = norm(d, wy) / norm(P, wy)
    print(f"outside the kept modes both files exactly 0: {zeros_ok}")
    print(f"bit for bit identical: {differ == 0} ({differ} of {C.size} stored modes differ)")
    print(f"relative to the whole set:  ||C - P|| / ||P|| = {rel_whole:.3e}")
    ok = zeros_ok and rel_whole <= TOL_WN_WHOLE

    if fnl != 0 and G is not None:
        Gr = planes(ref_png, g_ref, N) if g_ref else G
        if g_ref:
            print(f"  G of the two folders ({g_here}, {g_ref}) identical: {np.array_equal(G, Gr)}")
        A_C, A_P = C - G, P - Gr
        ng_frac = norm(A_P, wy) / norm(P, wy)
        rel_ng = norm(d, wy) / norm(A_P, wy)
        s = np.sum(wy * A_C * np.conj(A_P)) / np.sum(wy * np.abs(A_P)**2)
        rms_ng = norm(A_P, wy) / np.sqrt(np.sum(wy * kept))
        iw = np.unravel_index(np.argmax(np.abs(d)), d.shape)
        print(f"non-Gaussian part P - G: {ng_frac:.3e} of the whole set (rms)")
        print(f"relative to the non-Gaussian part:  ||C - P|| / ||P - G|| = {rel_ng:.3e}  "
              f"(float32 rounding of the whole alone: ~{np.finfo(np.float32).eps / 2 / np.sqrt(3) / ng_frac:.0e})")
        print(f"best-fit factor of the non-Gaussian parts s = {s.real:.10f} {s.imag:+.1e}i")
        print(f"worst mode: |C - P| / rms(P - G) = {np.abs(d[iw]) / rms_ng:.3e} at y = {iw[0]}, z = {iw[1]}, x = {iw[2]}")
        good = rel_ng <= TOL_WN_NG and abs(s - 1) <= TOL_WN_S
        ok &= good
        print(f"{'PASS' if ok else 'FAIL'}: whole {rel_whole:.1e} (tol {TOL_WN_WHOLE:g}), non-Gaussian part "
              f"{rel_ng:.1e} (tol {TOL_WN_NG:g}), |s - 1| {abs(s - 1):.1e} (tol {TOL_WN_S:g}), zeros "
              f"{'right' if zeros_ok else 'WRONG'}")
    else:
        print(f"{'PASS' if ok else 'FAIL'}: whole {rel_whole:.1e} (tol {TOL_WN_WHOLE:g}), zeros "
              f"{'right' if zeros_ok else 'WRONG'}"
              + ("" if fnl != 0 else f"; f_NL = 0, so bit for bit identical expected: {differ == 0}"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="collider_nu1.2", help="model name: kernel_<name>_y.* (default collider_nu1.2)")
    ap.add_argument("--stem", help="compare png_slices/<stem>_y.* instead, e.g. phi_collider_nu1.2_fNL500_divided "
                                   "(white noise from PNG_Combine) or kernel_<name>")
    ap.add_argument("--ref", required=True, help="the reference run's folder (its run.par and png_slices/)")
    ap.add_argument("--run", default=".", help="the run folder to check (default: the current folder)")
    a = ap.parse_args()
    HERE = os.path.abspath(a.run)

    stem = a.stem or f"kernel_{a.name}"
    wn = WHITE_NOISE.match(stem)
    name = wn["name"] if wn else (stem[len("kernel_"):] if stem.startswith("kernel_") else a.name)
    here_png, ref_png = os.path.join(HERE, "png_slices"), os.path.join(a.ref, "png_slices")
    N, _ = zio.detect_slice(os.path.join(here_png, "Phi_gaussian_y.0"))
    box = zio.run_params(os.path.join(HERE, "run.par"))["BoxSize"]
    for p in (here_png, ref_png):
        if not os.path.exists(os.path.join(p, f"{stem}_y.0")):
            sys.exit(f"no {os.path.join(p, stem)}_y.0")
    print(f"this folder: {here_png}/{stem}_y.*")
    print(f"reference:   {os.path.abspath(ref_png)}/{stem}_y.*")
    print(f"N = {N}, BoxSize = {box:g}")
    inputs_ok, edges = same_inputs(name, here_png, ref_png, HERE, a.ref, N)
    h = N // 2
    wy = np.where((np.arange(h + 1) == 0) | (np.arange(h + 1) == h), 1.0, 2.0)[:, None, None]

    if stem.startswith("kernel_"):
        ok = compare_kernel(name, here_png, ref_png, N, box, edges, wy)
    else:
        fnl = float(wn["f"]) if wn else None
        ok = compare_set(stem, name, fnl, here_png, ref_png, N, wy)
    sys.exit(0 if ok and inputs_ok else 1)


if __name__ == "__main__":
    main()
