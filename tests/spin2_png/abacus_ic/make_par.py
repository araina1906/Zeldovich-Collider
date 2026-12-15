"""T9: write the .par for one standalone Abacus-IC (zeldovich_mpi) run on the spin2_PNG test noise.

Starts from a .par that is known to run with this generator and the ZD_WhiteNoise keys
(/flare/Abacus/helenshao/ICs/wn_layout_test/test_B_xfast.par: an expanded AbacusAurora par2,
FLAMINGO cosmology) and replaces every key that depends on the box, the grid or the cosmology by
the values the test noise was made with (abacus_cosm000, L = 1000 Mpc/h, N = 256; the same values
as in the noise's own png_noise.par). The cosmology has to match the noise: the non-Gaussian
term s K was built with this cosmology's P_prim and transfer function.

  python3 make_par.py OUT.par IC_DIR WHITE_NOISE_STEM
"""
import re, sys

TEMPLATE = "/flare/Abacus/helenshao/ICs/wn_layout_test/test_B_xfast.par"
COSM = "/home/helenshao/InitialConditions/AbacusAurora/Cosmologies/abacus_cosm000"
CODE = "/home/helenshao/abacus-store/25e7b5d9b4044456c549a4f695dfe2839ed93f45"

out, ic_dir, stem = sys.argv[1:4]
new = {
    # box and grid (the noise: BOX = 1000, N = 256)
    "BoxSize": "1000.0", "ICPositionRange": "1000.0", "NP": str(256 ** 3), "CPD": "35", "NumZRanks": "1",
    # abacus_cosm000 (Cosmologies/abacus_cosm000/cosm.def and the noise's png_noise.par)
    "H0": "67.36", "Omega_M": "0.315192", "Omega_DE": "0.684808", "Omega_Smooth": "0.001420", "Omega_K": "0.0",
    "N_ur": "2.0328", "N_ncdm": "1.0", "n_s": "0.9649",
    "omega_b": "0.02237", "omega_cdm": "0.12", "omega_ncdm": "0.0006442", "w0": "-1.0", "wa": "0.0",
    "ZD_Pk_filename": f'"{COSM}/CLASS_power"', "ZD_Pk_file_redshift": "1.0",
    "ZD_Pk_sigma_ratio": "0.021139501553941786", "ZD_f_cluster": "0.9954948095129318",
    "InitialRedshift": "99.0",
    # as Simulations/PNG.par2 sets for the PNG sims
    "ZD_CornerModes": "0", "ZD_WhiteNoiseLayout": '"xfast"',
    # this run
    "ZD_PLT_filename": f'"{CODE}/build/subprojects/zeldovich_mpi/eigmodes128"',
    "InitialConditionsDirectory": f'"{ic_dir}"', "ZD_WhiteNoise": f'"{stem}"',
    "SimName": '"spin2_png_T9"', "ICFormat": '"RVZel_2D"',
}
seen = set()
lines = []
for line in open(TEMPLATE):
    m = re.match(r"\s*([A-Za-z_0-9]+)\s*=", line)
    if m and m.group(1) in new:
        key = m.group(1)
        if key in seen:
            continue                      # the template repeats a few keys; keep one
        seen.add(key)
        line = f"{key} = {new[key]}\n"
    lines.append(line)
lines += [f"{k} = {v}\n" for k, v in new.items() if k not in seen]
open(out, "w").writelines(lines)
print(f"wrote {out}: {len(seen)} keys replaced, {len(new) - len(seen)} added")
