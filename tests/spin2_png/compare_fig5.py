"""Plot the T11 result (bispec_quadrupole.py) next to the curves of arXiv:2609.35713 Supp. Fig. 5.

  python3 compare_fig5.py BISPEC_PREFIX.txt OUT.png

Top: the L_2-weighted estimator, Eq. 11 as written: our measurement against our template.
Bottom: the plain binned bispectrum (no L_2 weight) with the paper's theory curve, read from the PDF
(paper_fig5_digitized.txt). The paper's simulation points are in that file too but are not drawn:
they could not be read reliably from the figure. In the squeezed bins the paper's theory curve follows this quantity
with half our amplitude, f [L_2 P1 P2 + 2 perms] against our 2 f [...]; printed below.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:                                   # local plot style; the default matplotlib style is used without it
    sys.path.insert(0, os.path.expanduser("~/InitialConditions/hackAurora"))
    from plot_style import apply_plot_style
    apply_plot_style("fresco")
except Exception:
    pass

d = np.loadtxt(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
pap = np.loadtxt(os.path.join(here, "paper_fig5_digitized.txt"))
idx, bins = d[:, 0], d[:, 1:4].astype(int)
thw, ow, ew = d[:, 6] * 1e13, d[:, 7] * 1e13, d[:, 8] * 1e13
thp, op, ep = d[:, 11] * 1e13, d[:, 12] * 1e13, d[:, 13] * 1e13
labels = ["%d%d%d" % tuple(b) for b in bins]

# paper theory against our plain-bispectrum template
a_all = np.sum(pap[:, 1] * thp) / np.sum(thp ** 2)
sq = (bins[:, 0] == 0) & (bins[:, 1] >= 2)                     # one side in the lowest bin
a_sq = np.sum(pap[sq, 1] * thp[sq]) / np.sum(thp[sq] ** 2)
print(f"paper theory / our plain-bispectrum template (AMP = 2): all bins {a_all:.3f}, "
      f"squeezed bins (0jl, j >= 2) {a_sq:.3f}")
r = pap[:, 1] / (0.5 * thp)
print("per-bin paper theory / (0.5 x ours):")
for i in range(len(idx)):
    print(f"  {int(idx[i]):2d} {labels[i]}  paper th {pap[i, 1]:+.3f}  sim {pap[i, 2]:+.3f}   ours/2 {0.5 * thp[i]:+.3f}"
          f"  measured/2 {0.5 * op[i]:+.3f}   ratio {r[i]:+.2f}")

fig, ax = plt.subplots(2, 1, figsize=(15, 11), sharex=True)
ax[0].plot(idx, thw, "-", color="C1", label=r"template $2f[\mathcal{L}_2 P_1P_2+{\rm perms}]$ through Eq. 11")
ax[0].errorbar(idx, ow, ew, fmt="o", ms=4, color="C0", label=r"our ICs, $(B_+-B_-)/2$, 20 realizations")
ax[0].set_ylabel(r"$(k_1k_2k_3)^2 B_{L=2}$  [$10^{-13}$]")
ax[0].set_title(r"$\mathcal{L}_2$-weighted estimator (Eq. 11 as written), $f_{\rm NL}^{s=2}=300$")
ax[0].legend()
ax[1].plot(idx, thp, "-", color="C1", label=r"our template, $2f[\ldots]$")
ax[1].plot(idx, 0.5 * thp, "--", color="C1", label=r"half our template, $f[\ldots]$")
ax[1].errorbar(idx, op, ep, fmt="o", ms=4, color="C0", label="our ICs, 20 realizations")
ax[1].plot(pap[:, 0], pap[:, 1], "-", color="k", lw=1.2, label="paper Fig. 5: theory")
ax[1].set_ylabel(r"$(k_1k_2k_3)^2 B(k_1,k_2,k_3)$  [$10^{-13}$]")
ax[1].set_title("plain binned bispectrum (no weight), with the paper's theory curve")
ax[1].set_xticks(idx)
ax[1].set_xticklabels(labels, rotation=90, fontsize=9)
ax[1].set_xlabel("bin triple (k-bin indices, 6 bins from 0.01 to 0.15 h/Mpc)")
ax[1].legend(ncol=2)
for a in ax:
    a.axhline(0, color="0.6", lw=0.8)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=130)
print("wrote", sys.argv[2])
