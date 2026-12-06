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
def fwhm_to_sigma(fwhm):
    return fwhm / (2 * np.sqrt(2 * np.log(2)))


def dose_profile(x, shots_z, weights=None, fwhm=SHOT_FWHM):
    """Sum of unit-peak Gaussians of width fwhm (μm) = dose. weights - per-shot multiplicative factors."""
    sigma = fwhm_to_sigma(fwhm)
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


def written_erv(x, shots_z, weights=None, model='dose', fwhm=SHOT_FWHM):
    """
    ERV written by a set of shots.
    model='dose'     : ERV = F(sum of Gaussians), F - saturation curve (baseline hypothesis)
    model='additive' : ERV = FIRST_SHOT_ERV * sum of Gaussians (no saturation)
    """
    D = dose_profile(x, shots_z, weights, fwhm)
    if model == 'dose':
        return erv_from_dose(D)
    elif model == 'additive':
        return FIRST_SHOT_ERV * D
    raise ValueError(model)


def writing_order(n_shots, n_passes=1):
    """
    Order of writing for a plan with shots sorted left to right.
    The plan is split into n_passes interleaved sub-plans (shots i, i+n, i+2n, ...), each covering the whole
    parabola with 1/n of the dose; every pass goes left to right.
    Returns (index of the pass for every shot, order number of every shot in time).
    """
    idx = np.arange(n_shots)
    pass_id = idx % n_passes
    order = np.argsort(pass_id * n_shots + idx, kind='stable')  # shots sorted by (pass, position)
    t_rank = np.empty(n_shots, dtype=int)
    t_rank[order] = np.arange(n_shots)
    return pass_id, t_rank


def apply_writing_errors(shots_z, amp_error=0.0, pos_error=0.0, drift=0.0, drift_length=1000.0,
                         power_drift=0.0, power_corr_time=600.0, power_sensitivity=5.0, shot_period=1.1,
                         n_passes=1, pass_pos_error=0.0, pass_amp_error=0.0,
                         stage_periodic_amp=0.0, stage_periodic_period=1000.0, stage_periodic_phase=None, rng=None):
    """
    Random writing errors. Shots are assumed sorted left to right (as returned by make_plan).

    Independent shot-to-shot errors:
      amp_error         - relative std of the dose of every single shot (0.01 = 1 %);
      pos_error         - std of the position of every shot, μm (stage repeatability).
    Slow drift along z (not tied to time):
      drift, drift_length - relative std of the dose and its correlation length, μm.
    Laser power drift in time:
      power_drift       - relative std of the laser power (0.01 = 1 %);
      power_corr_time   - its correlation time, s (Ornstein–Uhlenbeck process);
      power_sensitivity - d ln(dose)/d ln(power): 1 % of power changes the dose of a shot by
                          power_sensitivity %; to be calibrated (thermal model / experiment);
      shot_period       - s per shot (time = shot_period × order of writing).
    Several passes (see writing_order): the profile is written in n_passes interleaved passes,
    the stage goes back to the start between passes:
      pass_pos_error    - std of a rigid shift of each pass, μm (re-positioning of the sample);
      pass_amp_error    - relative std of the dose of each pass (e.g. transverse re-alignment in the beam).
    Systematic stage error (lead screw), the same in every pass:
      stage_periodic_amp, stage_periodic_period - real position = z + amp·sin(2πz/period + phase), μm;
      stage_periodic_phase - phase, rad (None -> random).
    Returns (shot positions, per-shot weights, shot times in s) to be passed to written_erv.
    """
    rng = np.random.default_rng() if rng is None else rng
    z = np.array(shots_z, dtype=float)
    n = len(z)
    w = np.ones(n)
    pass_id, t_rank = writing_order(n, n_passes)
    t = t_rank * shot_period
    if amp_error:
        w *= np.clip(1 + amp_error * rng.standard_normal(n), 0, None)
    if drift:
        g = np.arange(z.min() - 3 * drift_length, z.max() + 3 * drift_length, drift_length / 20)
        k = np.exp(-np.arange(-3 * drift_length, 3 * drift_length + 1e-9, drift_length / 20) ** 2
                   / (2 * (drift_length / 2) ** 2))
        f = np.convolve(rng.standard_normal(len(g)), k, mode='same')
        w *= np.clip(1 + np.interp(z, g, f / np.std(f) * drift), 0, None)
    if power_drift:
        # OU process sampled in writing order: P(t) = 1 + power_drift * u(t), <u u> = exp(-|dt|/tau)
        a = np.exp(-shot_period / power_corr_time)
        u = np.empty(n)
        u[0] = rng.standard_normal()
        e = rng.standard_normal(n) * np.sqrt(1 - a ** 2)
        for i in range(1, n):
            u[i] = a * u[i - 1] + e[i]
        P = 1 + power_drift * u                       # in time order
        w *= np.clip(P[t_rank] ** power_sensitivity, 0, None)
    if pass_amp_error:
        w *= np.clip(1 + pass_amp_error * rng.standard_normal(n_passes), 0, None)[pass_id]
    if stage_periodic_amp:
        ph = rng.uniform(0, 2 * np.pi) if stage_periodic_phase is None else stage_periodic_phase
        z = z + stage_periodic_amp * np.sin(2 * np.pi * z / stage_periodic_period + ph)
    if pass_pos_error:
        z = z + (pass_pos_error * rng.standard_normal(n_passes))[pass_id]
    if pos_error:
        z = z + pos_error * rng.standard_normal(n)
    return z, w, t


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


def count_modes_in_tolerance(x, f, V, region, FSR_target, tol=0.10, loc_threshold=0.99):
    """
    Number of consecutive modes starting from the deepest one (q = 0) that are localized in region
    and whose neighbouring spacings FSR_q are all within ±tol of FSR_target.
    """
    P = V ** 2
    P = P / P.sum(1)[:, None]
    inside = (x >= region[0]) & (x <= region[1])
    loc = P[:, inside].sum(1) >= loc_threshold
    fsr = np.diff(f)
    n = 0
    for q in range(len(fsr)):
        if not (loc[q] and loc[q + 1]) or abs(fsr[q] / FSR_target - 1) > tol:
            break
        n += 1
    return n + 1 if n else 0


def make_grid(L=10000.0, dx=5.0):
    return np.arange(-L / 2, L / 2 + dx / 2, dx)
