"""Convert one Abacus "all" time slice to the HDF5 snapshot layout Rockstar reads with
FILE_FORMAT = "AREPO" (the format of the earlier rockV2 Rockstar runs).

  python abacus_to_rockstar.py RUN_DIR OUT_DIR
  env: Z (2.0)

One HDF5 file per Abacus file: OUT_DIR/snap_0.<block>.hdf5, block = 0 .. NBLOCK-1 (the script prints
NBLOCK; rockstar_one.sh passes it on as NUM_BLOCKS).

Units written (Rockstar's AREPO reader, io/io_arepo.c):
  Coordinates  Mpc/h comoving in [0, L)            (AREPO_LENGTH_CONVERSION = 1)
  Velocities   v_pec / sqrt(a) [km/s]              (Rockstar multiplies by sqrt(a) to get peculiar km/s)
  ParticleIDs  int64, unique
  MassTable    particle mass in 1e10 Msun/h        (AREPO_MASS_CONVERSION = 1e10)
"""
import glob, os, sys
import numpy as np
import asdf, h5py
from abacusnbody.data.read_abacus import read_asdf

Z = float(os.environ.get("Z", 2.0))
run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
files = sorted(glob.glob(f"{run}/subsamples/z{Z:.3f}/**/*.asdf", recursive=True))
assert files, f"no z{Z:.3f} particle files under {run}/subsamples"
with asdf.open(files[0]) as af:
    hdr = dict(af["header"])
L, Om, h = float(hdr["BoxSize"]), float(hdr["Omega_M"]), float(hdr["H0"]) / 100.0
a = float(hdr["ScaleFactor"])
NP = int(hdr["NP"])
PPD = int(round(NP ** (1.0 / 3.0)))
mass = float(hdr["ParticleMassHMsun"]) / 1e10
total = 0
for blk, f in enumerate(files):
    t = read_asdf(f, load=("pos", "vel", "pid"))
    pid = np.asarray(t["pid"])
    # The "all" slice also holds MAP tracer entries (a pid component outside 0 .. ppd-1): drop them.
    dm = (pid < PPD).all(axis=1) if pid.ndim == 2 else np.ones(len(pid), bool)
    pid = pid[dm]
    pos = np.mod(np.asarray(t["pos"], np.float32)[dm] + np.float32(0.5 * L), np.float32(L))
    pos[pos >= L] = 0.0                                   # float32 rounding of values just below 0
    vel = (np.asarray(t["vel"], np.float32)[dm] / np.float32(np.sqrt(a)))
    if pid.ndim == 2:                                     # Lagrangian (i, j, k) triplet -> one integer
        pid = (pid[:, 0].astype(np.int64) << 32) | (pid[:, 1].astype(np.int64) << 16) | pid[:, 2].astype(np.int64)
    pid = pid.astype(np.int64)
    n = len(pos)
    npart = np.zeros(6, np.uint64); npart[1] = n
    with h5py.File(f"{out}/snap_0.{blk}.hdf5", "w") as hf:
        H = hf.create_group("Header")
        H.attrs["NumPart_ThisFile"] = npart
        H.attrs["NumPart_Total"] = np.array([0, NP & 0xFFFFFFFF, 0, 0, 0, 0], np.uint32)
        H.attrs["NumPart_Total_HighWord"] = np.array([0, NP >> 32, 0, 0, 0, 0], np.uint32)
        H.attrs["MassTable"] = np.array([0, mass, 0, 0, 0, 0], np.float64)
        H.attrs["Time"] = a
        H.attrs["Redshift"] = 1.0 / a - 1.0
        H.attrs["BoxSize"] = L
        H.attrs["NumFilesPerSnapshot"] = np.int32(len(files))
        H.attrs["Omega0"] = Om
        H.attrs["OmegaLambda"] = 1.0 - Om
        H.attrs["HubbleParam"] = h
        g = hf.create_group("PartType1")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("ParticleIDs", data=pid)
    total += n
    print(f"  block {blk}: {n} particles", flush=True)
assert total == NP, f"wrote {total} particles, header says NP = {NP}"
print(f"NBLOCK={len(files)} NP={NP} a={a:.6f} L={L:g} Om={Om} h={h} mass={mass * 1e10:.6e} Msun/h")
