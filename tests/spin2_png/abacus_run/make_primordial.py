"""Write CLASS_primordial_dimensional for a cosmology directory (needed by the PNG noise dump).

  python3 make_primordial.py COSM_DIR NAME

Reads A_s, n_s, h (and alpha_s, k_pivot = 0.05/Mpc) from COSM_DIR/CLASS.ini and the k grid of
COSM_DIR/CLASS_power, and writes P(k_h) = (2 pi^2 / k_h^3) P_R(k_h h) in (Mpc/h)^3, with
P_R(k) = A_s (k / k_pivot)^(n_s - 1 + alpha_s ln(k / k_pivot) / 2), k in 1/Mpc.
"""
import re, sys
import numpy as np

d, name = sys.argv[1], sys.argv[2]
ini = dict(re.findall(r"^\s*(\w+)\s*=\s*([^#\s]+)", open(f"{d}/CLASS.ini").read(), re.M))
As, ns, h = float(ini["A_s"]), float(ini["n_s"]), float(ini["h"])
alpha, kp = float(ini.get("alpha_s", 0.0)), 0.05
kh = np.loadtxt(f"{d}/CLASS_power", usecols=0)
x = np.log(kh * h / kp)
PR = As * np.exp((ns - 1 + 0.5 * alpha * x) * x)
P = 2 * np.pi ** 2 / kh ** 3 * PR
with open(f"{d}/CLASS_primordial_dimensional", "w") as f:
    f.write(f"# Primordial curvature power, dimensional, {name}\n")
    f.write(f"# A_s={As:g} n_s={ns:g} h={h:g} k_pivot=0.05 1/Mpc alpha_s={alpha:g}\n")
    f.write("# k in h/Mpc, P in (Mpc/h)^3, P = (2 pi^2 / k_h^3) * P_R(k_h*h)\n")
    f.write("# same k grid as CLASS_power (z=1 matter spectrum is a different file)\n")
    for a, b in zip(kh, P):
        f.write(f"{a:.12e} {b:.12e}\n")
print(f"wrote {d}/CLASS_primordial_dimensional ({len(kh)} rows)")
