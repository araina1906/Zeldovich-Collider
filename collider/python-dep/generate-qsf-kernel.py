import os
import numpy as np
import mpmath as mp
from scipy.integrate import simpson

import ICutils as ic

from mpmath import mpf, mpc, im, re, conj
from mpmath import hankel1, hankel2, sqrt, exp, hyp2f2, gamma, rgamma, psi, log
from mpmath import sin, cos, tan, csc, sec, cot
from mpmath import sinh, cosh, tanh, csch, sech, coth
from mpmath import quad
from mpmath import diff 
from mpmath import euler, digamma
from mpmath import besselj, factorial, gamma


'''
    useful functions for building the mixed propagator numerically
    the mixed propagator is then used to evaluate the cubic interaction
    numerically across any values of k1,k2,k3...
'''

def ret_np(vals):
    return np.array(vals,dtype='complex')

def m2nu(m):
    m = mpf(m)
    return sqrt(9/4-m**2)

def nu2m(nu):
    nu = mpc(nu.real, nu.imag)
    return sqrt(9/4 - nu**2)

def C(nu):

    nu = mpc(nu.real,nu.imag)
    return sqrt(2*np.pi)*exp(1j*np.pi*(1/4-nu/2))*sec(np.pi*nu)

def fp(z,nu):

    z = mpc(z.real,z.imag)
    nu = mpc(nu.real,nu.imag)
    A = ((z**(nu+1/2))/(2**nu)/(nu+1/2))*rgamma(nu+1)
    a1, a2, b1, b2 = nu+1/2, nu+1/2, nu+3/2, 2*nu+1 

    return A*hyp2f2(a1 ,a2, b1, b2, -2j*z)

def fm(z,nu):

    z = mpc(z.real,z.imag)
    nu = mpc(nu.real,nu.imag)
    A = ((z**(nu+1/2))/(2**nu)/(nu+1/2))*rgamma(nu+1)
    a1, a2, b1, b2 = nu+1/2, nu+1/2, nu+3/2, 2*nu+1 

    return A*hyp2f2(a1 ,a2, b1, b2, 2j*z)

def Ip(z,nu):

    z = mpc(z.real,z.imag)
    nu = mpc(nu.real,nu.imag)
    boltzmann_factor = exp(-np.pi*im(nu))

    t1 = C(nu) + (cot(np.pi*nu)-1j)*fp(z,nu) - csc(np.pi*nu)*fp(z,-nu)
    t2 = conj(C(nu)) + (cot(np.pi*conj(nu))+1j)*fp(z,conj(nu)) - csc(np.pi*conj(nu))*fp(z,-conj(nu))
    h2 = hankel2(conj(nu),z)
    h1 = hankel1(nu,z)
    
    prop = t1*h2 + t2*h1

    return (z**(3/2))*boltzmann_factor*prop

def Im(z,nu):

    z = mpc(z.real,z.imag)
    nu = mpc(nu.real,nu.imag)
    boltzmann_factor = exp(-np.pi*im(nu))

    t1 = C(nu) + (cot(np.pi*nu)-1j)*fm(z,nu) - csc(np.pi*nu)*fm(z,-nu)
    t2 = conj(C(nu)) + (cot(np.pi*conj(nu))+1j)*fm(z,conj(nu)) - csc(np.pi*conj(nu))*fm(z,-conj(nu))
    h2 = hankel2(conj(nu),z)
    h1 = hankel1(nu,z)
    
    prop = t1*h2 + t2*h1
    
    return (z**(3/2))*boltzmann_factor*prop


def Ihat_p(z, nu):
    z = mpc(z)
    return Ip(z, nu) / z**mpf(1.5)

def alpha_hom(nu):
    
    nu = mpc(nu)
    return 4*sqrt(2*mp.pi)*sin(mp.pi/4 + mp.pi*nu/2) / sin(2*mp.pi*nu)

def A_hom(nu):
    
    nu = mpc(nu)
    return -sqrt(2/mp.pi) * 2**(-nu) * gamma(-nu) / cos(mp.pi/4 + mp.pi*nu/2)

def c_coefs(nu, n):
    
    nu = mpc(nu)
    c = []
    for k in range(n + 1):
        source = (4/mp.pi) * (-1j)**k / factorial(k)
        prev = c[k-2] if k >= 2 else 0
        c.append(-(source + prev) / ((k + mpf(1)/2)**2 - nu**2))
    return c

def Ihat_IR(z, nu, n=1):
    
    z, nu = mpc(z), mpc(nu)
    hom = 0
    for s in (+1, -1):
        hom += alpha_hom(s*nu) * sum((-1)**m * (z/2)**(2*m + s*nu) / (factorial(m) * gamma(m + s*nu + 1))
                                     for m in range(n//2 + 1))
    loc = sum(ck * z**(k + mpf(1)/2) for k, ck in enumerate(c_coefs(nu, n)))
    return hom + loc

def K_UV(nu):
    
    nu = mpc(nu)
    return (-euler - psi(0, mpf(1)/2 + nu) - psi(0, mpf(1)/2 - nu)
            - mp.pi/cos(mp.pi*nu) - 1j*mp.pi/2)

def Ihat_UV(z, nu):
    
    z = mpc(z)
    return -(2j/mp.pi) * exp(-1j*z) / sqrt(z) * (log(2*z) + K_UV(nu))


'''
    useful functions for carrying out the integration for the 
    cubic vertices involving the mixed propagator. The integrals then
    enter the bispectrum and the shape function and the kernel

'''

###### UV integration

def integrand(z, nu, r2, r3):
    return sqrt(z) * Ihat_p(z, nu) * Ihat_p(r2*z, nu) * Ihat_p(r3*z, nu)


def J_UV(nu, r2, r3, z_cut=1, s_max=12):
    def f(s):
        z = mpc(z_cut, -s)
        return integrand(z, nu, r2, r3) * (-1j)       # dz = -i ds
    return quad(f, [0, 1, 3, s_max])                  # break points help quad with the fast early decay


###### IR integration

def integrand_IR(z, nu, r2, r3, n=2):
    
    return sqrt(z) * Ihat_IR(z, nu, n) * Ihat_IR(r2*z, nu, n) * Ihat_IR(r3*z, nu, n)


def IR_tail(nu, r2, r3, z_min):
        
    A  = A_hom(-nu)                                     
    c1 = im(c_coefs(nu, 1)[1])                          
    w  = (r2*r3)**(-nu) + r2**1.5 * r3**(-nu) + r3**1.5 * r2**(-nu)
    p  = 3 - 2*nu
    
    return float(mp.re(c1 * A**2 * w * mpf(z_min)**p / p))


def J_IR(nu, r2, r3, z_cut=1, z_min=1e-20, n=2, N=2000):
        
    u = np.linspace(np.log(z_min), np.log(z_cut), N)
    z = np.exp(u)
    f = ret_np([integrand_IR(zi, nu, r2, r3, n) for zi in z])
    J = simpson(f * z, x=u)
    
    if mpc(nu).imag == 0:                               
        J = 1j * (J.imag + IR_tail(nu, r2, r3, z_min))
    
    return J


def compute_J_direct(nu, r2, r3, z_cut=1, n=10):
    ## slow reference: recomputes every \hat I_+ on each call

    assert 0 < r2 <= 1 and 0 < r3 <= 1, "k1 must be the largest side"
    J_ir = J_IR(nu, r2, r3, z_cut=z_cut, n=n)
    s_max = 24 / (1 + r2 + r3)
    
    with mp.workdps(15 + int(s_max)):
        J_uv = J_UV(nu, r2, r3, z_cut=z_cut, s_max=s_max)

    return J_ir.imag + float(im(J_uv))


'''
    We implement the integration by first cache-ing the values of the mixed
    propagator, and then the integration is carried out quickly. The cache-ing
    is the slow step because the Ip calls are slow, but doing the integral with
    the cached values is very quick
'''



K_MIN = 8e-4                     # h/Mpc
K_MAX = 5.0                      # h/Mpc
R_MIN = K_MIN / K_MAX            # = 1.6e-4

## Fixed integration grids, shared by every (r2, r3)
## so \hat I_+ can be stored on them once and reused.

Z_CUT = 1.0                      # IR / UV split
Z_MIN = 1e-20                    # start of the IR grid (light fields add the tail below it)
N_IR  = 2000                     # IR points, evenly spaced in u = ln z
N_IR_SERIES = 10                 # order of the IR power series for \hat I_+
S_MAX = 24.0                     # end of the UV line; e^{-(1 + r2 + r3) S_MAX} <= e^{-24}
UV_PANELS = [0, 1, 3, 8, 24]     # Gauss-Legendre panels in s (the integrand changes fastest near s = 0)
UV_ORDER  = 32                   # Gauss-Legendre points per panel
UV_DPS    = 40                   # working digits on the UV line (~0.9 digits lost per unit of s)

# IR grid: z = e^u, Simpson in u
u_IR = np.linspace(np.log(Z_MIN), np.log(Z_CUT), N_IR)
z_IR = np.exp(u_IR)

# UV grid: s nodes and weights, Gauss-Legendre on each panel
s_UV, w_UV = [], []
for a, b in zip(UV_PANELS[:-1], UV_PANELS[1:]):
    x, w = np.polynomial.legendre.leggauss(UV_ORDER)
    s_UV.append(0.5 * (b - a) * x + 0.5 * (b + a))
    w_UV.append(0.5 * (b - a) * w)
s_UV, w_UV = np.concatenate(s_UV), np.concatenate(w_UV)
z_UV = Z_CUT - 1j * s_UV                 # points on the line z = z_cut - i s




Ihat_cache = {}

## Slow run: leave this True, so missing ratios are computed (and can then be saved).
## Fast run: set it False after load_cache, so a missing ratio is an error instead of
## a silent 3-5 s computation.
COMPUTE_MISSING = True

def find_cached_r(nu, r):
    ## the stored ratio equal to r (to 1e-9), or None. A tolerance instead of exact
    ## equality, because the same ratio computed two ways can differ in the last digits.

    for (n, rr) in Ihat_cache:
        if n == complex(nu) and abs(rr / r - 1) < 1e-9:
            return rr
    return None


def Ihat_on_grids(nu, r):
    ## returns (\hat I_+(r z) on the IR grid, \hat I_+(r z) on the UV line),
    ## computing them the first time and reading them from the cache after that

    rr = find_cached_r(nu, r)
    if rr is not None:
        return Ihat_cache[(complex(nu), rr)]

    if not COMPUTE_MISSING:
        raise KeyError(f"r = {r} is not in the cache for nu = {complex(nu)}; build it in the slow run")

    ir = ret_np([Ihat_IR(r * z, nu, N_IR_SERIES) for z in z_IR])
    with mp.workdps(UV_DPS):
        uv = ret_np([Ihat_p(mpc(r * z.real, r * z.imag), nu) for z in z_UV])
    Ihat_cache[(complex(nu), float(r))] = (ir, uv)
    return ir, uv



def node_ratios(kmin, kmax, Nb):
    half_step = np.log(kmax / kmin) / (2 * Nb)
    return np.exp(-half_step * np.arange(2 * Nb + 1))


def build_cache(nu, r_values):
    for i, r in enumerate(r_values):
        Ihat_on_grids(nu, r)
        print(f"  nu = {complex(nu):.4f}: {i + 1}/{len(r_values)} ratios done", flush=True)


def cache_file(nu, folder):
    nu = complex(nu)
    return os.path.join(folder, f"Ihat_nu_{nu.real:.6f}{nu.imag:+.6f}j.npz")


def save_cache(nu, folder):
    rs = sorted(rr for (n, rr) in Ihat_cache if n == complex(nu))
    os.makedirs(folder, exist_ok=True)
    path = cache_file(nu, folder)
    np.savez(path,
             nu=complex(nu), r=np.array(rs),
             ir=np.array([Ihat_cache[(complex(nu), rr)][0] for rr in rs]),
             uv=np.array([Ihat_cache[(complex(nu), rr)][1] for rr in rs]),
             z_IR=z_IR, s_UV=s_UV, w_UV=w_UV,
             N_IR_SERIES=N_IR_SERIES, UV_DPS=UV_DPS)
    print(f"saved {len(rs)} ratios to {path}")
    return path


def load_cache(path):
    if not os.path.exists(path):
        raise SystemExit(f"no \\hat I_+ cache {path}: run `generate-qsf-kernel.py build` for this nu first "
                         "(or give --ihat-folder / set COLLIDER_QSF_IHAT)")
    d = np.load(path)
    same_grids = (np.array_equal(d["z_IR"], z_IR) and np.array_equal(d["s_UV"], s_UV)
                  and np.array_equal(d["w_UV"], w_UV)
                  and int(d["N_IR_SERIES"]) == N_IR_SERIES and int(d["UV_DPS"]) == UV_DPS)
    if not same_grids:
        raise ValueError(f"{path} was built on different integration grids; rebuild it")

    nu = complex(d["nu"])
    for rr, ir, uv in zip(d["r"], d["ir"], d["uv"]):
        Ihat_cache[(nu, float(rr))] = (ir, uv)
    print(f"loaded {len(d['r'])} ratios for nu = {nu:.4f} from {path}")
    return nu


def compute_J(nu, r2, r3):
    
    ## computes Im J as a function of the index \nu and the momentum ratios
    ## r2 = k2/k1 and r3 = k3/k1, with k1 the largest side (R_MIN <= r2, r3 <= 1).
    ## Same integral as compute_J_direct, but built from the cached \hat I_+.

    assert 0 < r2 <= 1 and 0 < r3 <= 1, "k1 must be the largest side"

    I1_ir, I1_uv = Ihat_on_grids(nu, 1.0)
    I2_ir, I2_uv = Ihat_on_grids(nu, r2)
    I3_ir, I3_uv = Ihat_on_grids(nu, r3)

    # IR piece: int dz sqrt(z) I I I = int du z^{3/2} I I I, Simpson in u = ln z
    J_ir = simpson(z_IR**1.5 * I1_ir * I2_ir * I3_ir, x=u_IR)
    if mpc(nu).imag == 0:                         # light field: add the piece from 0 to Z_MIN
        J_ir = J_ir.imag + IR_tail(nu, r2, r3, Z_MIN)
    else:
        J_ir = J_ir.imag

    # UV piece: z = z_cut - i s, dz = -i ds
    J_uv = np.sum(w_UV * np.sqrt(z_UV) * I1_uv * I2_uv * I3_uv * (-1j))

    return J_ir + J_uv.imag


HERE = os.path.dirname(os.path.abspath(__file__))
# The \hat I_+ cache: $COLLIDER_QSF_IHAT if set, else collider/data/qsf-Ihat (made by the first build).
# The J tables: ICutils.QSF_J_FOLDER ($COLLIDER_QSF_J, else collider/data/qsf-J). --ihat-folder and
# --j-folder override both.
CACHE_FOLDER = os.environ.get("COLLIDER_QSF_IHAT") or os.path.normpath(os.path.join(HERE, "..", "data", "qsf-Ihat"))
DATA_FOLDER  = ic.QSF_J_FOLDER


## The J table run_compute writes is read back, splined and turned into the kernel, shape
## function and bispectrum by ICutils: qsf_J_file, load_qsf_J, qsf_kernel, qsf_shapefunction,
## qsf_bispectrum.


'''
    two modes to run the script in
    'build'   - cache-ing the Ip values at the necessary r.z points for the integrals
    'compute' - carrying out the integrals and saving the Im J table (B, S, K: see ICutils)

'''

def nu_from_input(m=None, nu=None):
    ## the index nu from either a mass m (in units of H) or nu itself, exactly one of them.
    ## nu is real in (0, 3/2) for light fields (m < 3H/2) and imaginary, nu = i mu, for heavy ones.

    if (m is None) == (nu is None):
        raise ValueError("give exactly one of m or nu")
    if m is not None:
        return complex(m2nu(m))
    nu = complex(nu)
    if not ((nu.imag == 0 and 0 < nu.real < 1.5) or (nu.real == 0 and nu.imag > 0)):
        raise ValueError(f"nu = {nu} must be real in (0, 3/2) (light) or imaginary i*mu with mu > 0 (heavy)")
    return nu

def m_from_nu(nu):
    ## the mass in units of H for a given nu (real for every allowed nu)
    return float(re(nu2m(complex(nu))))


def run_build(nus, Nb, folder=CACHE_FOLDER):
    
    ## slow run: build and save the \hat I_+ cache for each nu

    rs = node_ratios(K_MIN, K_MAX, Nb)
    for nu in nus:
        print(f"m = {m_from_nu(nu):.4g} H (nu = {nu:.4f}): building {len(rs)} ratios")
        build_cache(nu, rs)
        save_cache(nu, folder)


def run_compute(nus, Nb, folder=CACHE_FOLDER, out_folder=DATA_FOLDER):
    
    ## fast run: load the cache and tabulate Im J(r2, r3) for every pair of node ratios

    global COMPUTE_MISSING
    COMPUTE_MISSING = False                    # every ratio must come from the slow run

    rs = node_ratios(K_MIN, K_MAX, Nb)
    os.makedirs(out_folder, exist_ok=True)
    for nu in nus:
        m = m_from_nu(nu)
        load_cache(cache_file(nu, folder))

        # J is symmetric in (r2, r3), so compute the upper triangle and mirror it
        J = np.zeros((len(rs), len(rs)))
        for i in range(len(rs)):
            for j in range(i, len(rs)):
                J[i, j] = J[j, i] = compute_J(nu, rs[i], rs[j])

        path = ic.qsf_J_file(nu, out_folder)
        np.savez(path, m=m, nu=nu, Nb=Nb, k_min=K_MIN, k_max=K_MAX, r=rs, J=J)
        print(f"m = {m:.4g} H (nu = {nu:.4f}): saved Im J on a {len(rs)} x {len(rs)} grid of ratios to {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QSF integral J: build the \\hat I_+ cache, or compute J from it.")
    parser.add_argument("mode", choices=["build", "compute"], help="build (slow) or compute (fast)")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--m", type=float, nargs="+", help="masses in units of H")
    which.add_argument("--nu", type=complex, nargs="+",
                       help="nu directly: real for light fields (e.g. 1.2), imaginary for heavy ones (e.g. 1.3j)")
    parser.add_argument("--Nb", type=int, required=True, help="number of log bins on [K_MIN, K_MAX]")
    parser.add_argument("--ihat-folder", default=CACHE_FOLDER, help="where the \\hat I_+ cache lives")
    parser.add_argument("--j-folder", default=DATA_FOLDER, help="where the J tables are written (compute only)")
    args = parser.parse_args()

    if args.m is not None:
        nus = [nu_from_input(m=m) for m in args.m]
    else:
        nus = [nu_from_input(nu=nu) for nu in args.nu]

    if args.mode == "build":
        run_build(nus, args.Nb, args.ihat_folder)
    else:
        run_compute(nus, args.Nb, args.ihat_folder, args.j_folder)
