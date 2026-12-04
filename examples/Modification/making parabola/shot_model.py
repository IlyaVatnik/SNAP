# -*- coding: utf-8 -*-
"""
Making a parabolic SNAP resonator with a CO2 laser: physics helpers.

- shot response (saturation curve fitted to the experimental Δr_eff(N));
- writing model: local "dose" from Gaussian shots -> ERV through the saturation curve;
- target profiles (pedestal + parabola, with fiber tilt);
- fast eigen-solver (same discretisation as SNAP_model.SNAP) and FSR analysis.

ERV convention (as in SNAP_model): Δλ/λ = ERV/(n·R_0). ERV in nm, x in μm.
See README.md (ТЗ) for details.
"""
import os
import sys
import types
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

# --- import SNAP_model from the repo (works both as package "SNAP" and as a plain checkout)
try:
    import bottleneck  # noqa: F401  (used by SNAP_model only for Green functions)
except ImportError:  # fall back to numpy so that the eigen-solver can still be used
    sys.modules['bottleneck'] = types.SimpleNamespace(nansum=np.nansum)
try:
    from SNAP import SNAP_model
except ImportError:
    sys.path.insert(0, REPO_ROOT)
    import SNAP_model

# =============================================================================
# Parameters
# =============================================================================
LAMBDA_0 = 1550.0      # nm
R_0 = 62.5             # μm
N_REF = 1.444          # refractive index
C_LIGHT = 299792458.0  # m/s

SHOT_FWHM = 50.0                            # μm
SHOT_SIGMA = SHOT_FWHM / (2 * np.sqrt(2 * np.log(2)))  # ≈ 21.2 μm

K0 = 2 * np.pi * N_REF / (LAMBDA_0 * 1e-3)  # 1/μm, same as SNAP_model.k0


# =============================================================================
# Shot response: Δr_eff(N) = R_s (1 - exp(-N/N_0)), N shots into one point
# =============================================================================
def load_shot_response(fname=os.path.join(HERE, 'shot_response.csv')):
    data = np.loadtxt(fname, delimiter=',', skiprows=1)
    return data[:, 0], data[:, 1]


def _sat(N, Rs, N0):
    return Rs * (1 - np.exp(-N / N0))


def fit_shot_response():
    N, R = load_shot_response()
    (Rs, N0), _ = curve_fit(_sat, N, R, p0=[10, 30])
    rms = np.sqrt(np.mean((_sat(N, Rs, N0) - R) ** 2))
    return Rs, N0, rms


R_S, N_0, FIT_RMS = fit_shot_response()


def erv_from_dose(D):
    """ERV (nm) produced by local dose D (in 'shots into one point' units)."""
    return R_S * (1 - np.exp(-np.asarray(D) / N_0))


def dose_from_erv(erv):
    """Inverse of erv_from_dose."""
    erv = np.asarray(erv, dtype=float)
    if np.any(erv >= R_S):
        raise ValueError('target ERV exceeds saturation R_s=%.2f nm' % R_S)
    return -N_0 * np.log(1 - erv / R_S)


FIRST_SHOT_ERV = float(erv_from_dose(1.0))  # nm, linear (additive) model amplitude


# =============================================================================
# Writing models
# =============================================================================
def dose_profile(x, shots_z, weights=None, sigma=SHOT_SIGMA):
    """Sum of unit-peak Gaussians (dose). weights - per-shot multiplicative factors."""
    shots_z = np.asarray(shots_z)
    if weights is None:
        weights = np.ones(len(shots_z))
    D = np.zeros_like(x, dtype=float)
    # chunked to keep memory small
    for i in range(0, len(shots_z), 2000):
        z = shots_z[i:i + 2000]
        w = weights[i:i + 2000]
        D += (w[None, :] * np.exp(-(x[:, None] - z[None, :]) ** 2 / (2 * sigma ** 2))).sum(1)
    return D


def written_erv(x, shots_z, weights=None, model='dose'):
    """
    ERV written by a set of shots.
    model='dose'     : ERV = F(sum of Gaussians), F - saturation curve (baseline hypothesis)
    model='additive' : ERV = FIRST_SHOT_ERV * sum of Gaussians (no saturation)
    """
    D = dose_profile(x, shots_z, weights)
    if model == 'dose':
        return erv_from_dose(D)
    elif model == 'additive':
        return FIRST_SHOT_ERV * D
    raise ValueError(model)


# =============================================================================
# Target profiles
# =============================================================================
def required_depth(FSR_Hz, l_um, n=N_REF, R0=R_0, lam=LAMBDA_0):
    """δr (nm) of parabola δr(1-(2z/l)^2) giving harmonic FSR (convention n·R_0, K=1)."""
    k = 2 * np.pi * n * FSR_Hz / C_LIGHT  # 1/m
    return n * (R0 * 1e-6) * (l_um * 1e-6) ** 2 / 8 * k ** 2 * 1e9


def harmonic_FSR(depth_nm, l_um, n=N_REF, R0=R_0):
    return C_LIGHT / (2 * np.pi * n) * np.sqrt(8 * depth_nm * 1e-9 / (n * R0 * 1e-6 * (l_um * 1e-6) ** 2))


def target_erv(x, depth, l, pedestal, z_c=0.0):
    """Pedestal + parabola inside |z-z_c|<l/2, zero outside (what has to be WRITTEN)."""
    u = (x - z_c) / (l / 2)
    return np.where(np.abs(u) <= 1, pedestal + depth * (1 - u ** 2), 0.0)


def fiber_tilt(x, tilt_nm_per_10mm, L_sample=10000.0):
    """Initial linear ERV variation of the fiber, zero at sample centre."""
    return tilt_nm_per_10mm * x / L_sample


# =============================================================================
# Eigen-solver and FSR analysis
# =============================================================================
def solve_modes(x, erv, n_modes=40):
    """
    Lowest n_modes of -d2/dx2 + U, U = -2 k0^2 ERV/(R_0 n) (exactly SNAP_model.SNAP discretisation,
    hard walls at the grid ends). Returns frequencies (Hz, ascending) and mode profiles (n_modes, N).
    """
    dx = x[1] - x[0]
    U = -2 * K0 ** 2 * np.asarray(erv) * 1e-3 / R_0 / N_REF
    d = 2 / dx ** 2 + U
    e = -np.ones(len(x) - 1) / dx ** 2
    n_modes = min(n_modes, len(x))
    E, V = eigh_tridiagonal(d, e, select='i', select_range=(0, n_modes - 1))
    lam = LAMBDA_0 - E * LAMBDA_0 / (2 * K0 ** 2)  # nm, as in SNAP.find_modes
    f = C_LIGHT / (lam * 1e-9)
    return f, V.T


def solve_modes_SNAP(x, erv, n_modes=40):
    """Same via SNAP_model.SNAP (slow, dense) - used to validate solve_modes."""
    s = SNAP_model.SNAP(x, erv, lambda_0=LAMBDA_0, R_0=R_0, refractive_index=N_REF)
    lam, distribs = s.find_modes()
    f = C_LIGHT / (lam[:n_modes] * 1e-9)
    return f, distribs.T[:n_modes]


def analyse_modes(x, f, V, region, n_work=10, loc_threshold=0.99):
    """
    region=(z1,z2): written region. A mode is 'localized' if ≥loc_threshold of |ψ|^2 is inside region.
    Returns dict with FSRs of the first n_work localized modes, whether they are consecutive
    (no delocalized state between them) and mode centres.
    """
    P = V ** 2
    P = P / P.sum(1)[:, None]
    inside = (x >= region[0]) & (x <= region[1])
    frac = P[:, inside].sum(1)
    loc = frac >= loc_threshold
    centres = (P * x[None, :]).sum(1)
    idx = np.where(loc)[0]
    res = dict(n_localized=int(loc.sum()), frac=frac, centres=centres)
    if len(idx) < n_work + 1:
        res.update(ok_confined=False, FSR=np.array([]), idx=idx)
        return res
    use = idx[:n_work + 1]
    consecutive = np.all(np.diff(use) == 1) and use[0] == 0
    res.update(ok_confined=bool(consecutive), FSR=np.diff(f[use]), idx=use)
    return res


def make_grid(L=10000.0, dx=5.0):
    return np.arange(-L / 2, L / 2 + dx / 2, dx)
