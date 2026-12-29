# -*- coding: utf-8 -*-
'''
Modification model: writing an ERV profile on a fiber by CO2 laser shots.

- shot response: ERV after N shots into one point, saturation fit dR(N) = R_s(1 - exp(-N/N_0)),
  loaded from modification_response/*.csv or from an ImpulseMaker calibration file (*.mjen);
- writing model: the local dose (sum of Gaussian shots) is converted to ERV through the saturation curve;
- writing errors: shot-to-shot dose and position, slow drift along z, laser power drift in time,
  interleaved passes with re-positioning errors, periodic stage (lead screw) error;
- inverse problem: shot plan for a target ERV (pedestal + parabola with a given axial FSR);
- export of the plan: csv (for any stage program) and ImpulseMaker *.ims ('Point by point');
- analysis of the written resonator with SNAP_model.SNAP (modes, FSR, number of modes within a tolerance).

ERV convention (as in SNAP_model): delta_lambda/lambda_0 = ERV/(n*R_0). ERV in nm, x and all other lengths in mm.
Example of use: examples/Modification/making parabola.
'''
__version__ = '2.0'  # 2.0: all lengths in mm (were mkm)
__date__ = '2026.12.07'

import json
import os

import numpy as np
from scipy.optimize import curve_fit

try:
    from . import SNAP_model
except ImportError:
    import SNAP_model

LIGHT_SPEED = 299792458.0  # m/s
RESPONSE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modification_response')
DEFAULT_RESPONSE_FILE = os.path.join(RESPONSE_FOLDER, 'shot_response.csv')
SHOT_FWHM = 0.032         # mm, FWHM of the single-shot dose (SNAP_ThermalModel); the ERV is wider because of
                          # saturation: 33.4 / 36.4 / 40.8 um after 10 / 30 / 60 shots (CO2_modification.md, section 5)
SHOT_PERIOD_S = 5         # s per shot (100 ms on + cooling + stage move), used for time estimates
# CO2 laser power fluctuations after warm-up (modification_response/laser_power_2021-06-13, see laser_power_stats):
# std 0.45-0.8 % (0.45-0.5 % at 6.8 W), correlation time ~1-2 min (40-60 s at 6.8 W). First ~60 s after
# switching on - transient up to ~10 %.
LASER_POWER_STD = 0.005
LASER_POWER_CORR_TIME = 60.0   # s
LASER_POWER_FOLDER = os.path.join(RESPONSE_FOLDER, 'laser_power_2021-06-13')


def fwhm_to_sigma(fwhm):
    return fwhm / (2 * np.sqrt(2 * np.log(2)))


# =============================================================================
# Shot response
# =============================================================================
class ShotResponse():
    '''
    ERV (nm) after N shots into one point: dR(N) = R_s (1 - exp(-N/N_0)), fitted to the calibration data.
    fname: *.csv (columns N_shots, dReff_nm; '#' comments) or ImpulseMaker calibration *.mjen
           (json with 'dR_avg(N)': [{'N_shots':..., 'dR_avg':...}, ...]).
    '''

    def __init__(self, fname=DEFAULT_RESPONSE_FILE):
        self.fname = fname
        self.N, self.dR = self.load(fname)
        (self.R_s, self.N_0), _ = curve_fit(self._sat, self.N, self.dR, p0=[max(self.dR) * 1.2, max(self.N) / 2])
        self.fit_rms = float(np.sqrt(np.mean((self._sat(self.N, self.R_s, self.N_0) - self.dR) ** 2)))
        self.first_shot = float(self.erv_from_dose(1.0))  # nm, ERV of a single shot

    @staticmethod
    def load(fname):
        if fname.endswith('.mjen'):
            with open(fname, 'r') as f:
                d = json.load(f)['dR_avg(N)']
            data = np.array([[i['N_shots'], i['dR_avg']] for i in d], dtype=float)
        else:
            data = np.genfromtxt(fname, delimiter=',', comments='#', skip_header=0, invalid_raise=False)
            data = data[~np.isnan(data).any(axis=1)]  # drops the column-name line
        return data[:, 0], data[:, 1]

    @staticmethod
    def _sat(N, Rs, N0):
        return Rs * (1 - np.exp(-N / N0))

    def erv_from_dose(self, D):
        '''ERV (nm) produced by local dose D (in units of "shots into one point").'''
        return self.R_s * (1 - np.exp(-np.asarray(D) / self.N_0))

    def dose_from_erv(self, erv):
        '''Inverse of erv_from_dose.'''
        erv = np.asarray(erv, dtype=float)
        if np.any(erv >= self.R_s):
            raise ValueError('target ERV {:.2f} nm exceeds saturation R_s={:.2f} nm'.format(erv.max(), self.R_s))
        return -self.N_0 * np.log(1 - erv / self.R_s)

    def __repr__(self):
        return 'ShotResponse(R_s={:.2f} nm, N_0={:.1f}, first shot {:.3f} nm, fit rms {:.2f} nm, file {})'.format(
            self.R_s, self.N_0, self.first_shot, self.fit_rms, os.path.basename(self.fname))


_default_response = None


def default_response():
    global _default_response
    if _default_response is None:
        _default_response = ShotResponse()
    return _default_response


# =============================================================================
# Writing models
# =============================================================================
def dose_profile(x, shots_z, weights=None, fwhm=SHOT_FWHM):
    '''Sum of unit-peak Gaussians of width fwhm (mm) = dose on the grid x (mm). weights - per-shot dose factors.'''
    sigma = fwhm_to_sigma(fwhm)
    shots_z = np.asarray(shots_z)
    if weights is None:
        weights = np.ones(len(shots_z))
    D = np.zeros_like(x, dtype=float)
    for i in range(0, len(shots_z), 2000):  # chunks to keep memory small
        z = shots_z[i:i + 2000]
        w = weights[i:i + 2000]
        D += (w[None, :] * np.exp(-(x[:, None] - z[None, :]) ** 2 / (2 * sigma ** 2))).sum(1)
    return D


def written_erv(x, shots_z, weights=None, fwhm=SHOT_FWHM, response=None):
    '''
    ERV (nm) written by a set of shots: ERV = F(sum of Gaussians), F - saturation curve of the response.
    weights - per-shot dose factors (writing errors), fwhm - single-shot FWHM, mm.
    '''
    response = response or default_response()
    return response.erv_from_dose(dose_profile(x, shots_z, weights, fwhm))


# =============================================================================
# Writing errors
# =============================================================================
def writing_order(n_shots, n_passes=1):
    '''
    Order of writing for a plan with shots sorted left to right.
    The plan is split into n_passes interleaved sub-plans (shots i, i+n, i+2n, ...), each covering the whole
    profile with 1/n of the dose; every pass goes left to right.
    Returns (index of the pass for every shot, order number of every shot in time).
    '''
    idx = np.arange(n_shots)
    pass_id = idx % n_passes
    order = np.argsort(pass_id * n_shots + idx, kind='stable')
    t_rank = np.empty(n_shots, dtype=int)
    t_rank[order] = np.arange(n_shots)
    return pass_id, t_rank


def apply_writing_errors(shots_z, amp_error=0.0, pos_error=0.0, drift=0.0, drift_length=1.0,
                         power_drift=0.0, power_corr_time=LASER_POWER_CORR_TIME, power_sensitivity=35.0,
                         shot_period=SHOT_PERIOD_S,
                         n_passes=1, pass_pos_error=0.0, pass_amp_error=0.0,
                         stage_periodic_amp=0.0, stage_periodic_period=1.0, stage_periodic_phase=None, rng=None):
    '''
    Random and systematic writing errors. Shots are assumed sorted left to right (as returned by make_plan).

    Independent shot-to-shot errors:
      amp_error         - relative std of the dose of every single shot (0.01 = 1 %);
      pos_error         - std of the position of every shot, mm (stage repeatability).
    Slow drift along z (not tied to time):
      drift, drift_length - relative std of the dose and its correlation length, mm.
    Laser power drift in time:
      power_drift       - relative std of the laser power (0.01 = 1 %); measured: LASER_POWER_STD = 0.5 %;
      power_corr_time   - its correlation time, s (Ornstein-Uhlenbeck process); measured: ~60 s;
      power_sensitivity - d ln(dose)/d ln(power). Default 35: SNAP_ThermalModel for a 100 ms shot at the power
                          reproducing the calibration (N_0~40, peak ~1387 C) gives 34-36 for dP=0.5-5 %
                          (relaxation rate ~ Arrhenius, 712 kJ/mol: +3 %/K, +1 % of power -> +14 K at the peak).
                          Realistic range 25-40 (515 kJ/mol above 1400 C would give ~25); to be checked
                          experimentally, e.g. N_0 at 6.8 W and at -5 % power (model: N_0 grows ~6.6 times);
      shot_period       - s per shot (time = shot_period x order of writing).
    Several passes (see writing_order), re-positioning of the sample between passes:
      pass_pos_error    - std of a rigid shift of each pass, mm;
      pass_amp_error    - relative std of the dose of each pass.
    Systematic stage error (lead screw), the same in every pass:
      stage_periodic_amp, stage_periodic_period - real position = z + amp*sin(2 pi z/period + phase), mm;
      stage_periodic_phase - rad (None -> random).
    Returns (shot positions, per-shot dose factors, shot times in s) to be passed to written_erv.
    '''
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
        a = np.exp(-shot_period / power_corr_time)
        u = np.empty(n)
        u[0] = rng.standard_normal()
        e = rng.standard_normal(n) * np.sqrt(1 - a ** 2)
        for i in range(1, n):
            u[i] = a * u[i - 1] + e[i]
        P = 1 + power_drift * u  # in time order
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


def laser_power_stats(fname, skip=60.0):
    """
    Fluctuations of the laser power from a power meter log (Thorlabs S322C csv: 4 header lines,
    columns power [W], time [ms]). The first `skip` seconds after switching on (warm-up) are dropped.
    Returns dict: mean power (W), relative std, peak-to-peak, correlation time at 1/e of the autocorrelation (s),
    and the Ornstein-Uhlenbeck fit of the structure function <(dP(t+lag)-dP(t))^2> = 2 sigma^2 (1-exp(-lag/tau)) + w^2
    (sigma, tau, w - white noise of the meter).
    """
    d = np.genfromtxt(fname, skip_header=4)
    P, t = d[:, 0], d[:, 1] * 1e-3
    on = np.where(P > 0.3 * P.max())[0]
    m = (t > t[on[0]] + skip) & (t < t[on[-1]] - 3)
    dt = np.median(np.diff(t[m]))
    tg = np.arange(t[m][0], t[m][-1], dt)
    delta = np.interp(tg, t[m], P[m])
    mean = delta.mean()
    delta = delta / mean - 1
    n = len(delta)
    dd = delta - delta.mean()
    acf = np.correlate(dd, dd, 'full')[n - 1:] / (dd.var() * np.arange(n, 0, -1))
    tau_e = np.argmax(acf < 1 / np.e) * dt
    lags = np.unique(np.round(np.logspace(0, np.log10(n // 3), 60)).astype(int))
    sf = np.array([np.mean((delta[k:] - delta[:-k]) ** 2) for k in lags])
    ou = lambda lag, s_, tau, w: 2 * s_ ** 2 * (1 - np.exp(-lag / tau)) + w ** 2
    (s_ou, tau_ou, w_ou), _ = curve_fit(ou, lags * dt, sf, p0=[delta.std(), 60, 1e-3],
                                        bounds=([0, 1, 0], [1, 5000, 1]))
    return dict(file=os.path.basename(fname), mean_W=float(mean), duration_min=float((tg[-1] - tg[0]) / 60),
                std=float(delta.std()), peak_to_peak=float(delta.max() - delta.min()), tau_1e_s=float(tau_e),
                ou_sigma=float(s_ou), ou_tau_s=float(tau_ou), white=float(w_ou))


# =============================================================================
# Target profiles
# =============================================================================
def make_grid(L=10.0, dx=0.005):
    '''Uniform grid of length L (mm) with step dx (mm) centred at 0.'''
    return np.arange(-L / 2, L / 2 + dx / 2, dx)


def required_depth(FSR_Hz, l, n=1.444, R_0=62.5e-3):
    '''Depth (nm) of the parabola depth*(1-(2z/l)^2) giving the harmonic axial FSR (Hz). l, R_0 in mm.'''
    k = 2 * np.pi * n * FSR_Hz / LIGHT_SPEED  # 1/m
    return n * (R_0 * 1e-3) * (l * 1e-3) ** 2 / 8 * k ** 2 * 1e9


def harmonic_FSR(depth, l, n=1.444, R_0=62.5e-3):
    '''Axial FSR (Hz) of the parabola depth*(1-(2z/l)^2), depth in nm, l and R_0 in mm.'''
    return LIGHT_SPEED / (2 * np.pi * n) * np.sqrt(8 * depth * 1e-9 / (n * R_0 * 1e-3 * (l * 1e-3) ** 2))


def target_erv(x, depth, l, pedestal, z_c=0.0):
    '''Pedestal + parabola inside |z-z_c|<l/2, zero outside (what has to be WRITTEN), nm.'''
    u = (x - z_c) / (l / 2)
    return np.where(np.abs(u) <= 1 + 1e-9, pedestal + depth * np.clip(1 - u ** 2, 0, None), 0.0)  # tolerance for rounding of x


def fiber_tilt(x, tilt_nm_per_10mm):
    '''Own linear ERV variation of the fiber, zero at x=0 (x in mm), nm.'''
    return tilt_nm_per_10mm * x / 10.0


# =============================================================================
# Inverse problem: shot plan
# =============================================================================
def shot_density(x, erv_target, fwhm=SHOT_FWHM, response=None):
    '''Shot density (shots per mm) needed to write erv_target (nm) on the grid x (mm).'''
    response = response or default_response()
    D = response.dose_from_erv(erv_target)
    return D / (np.sqrt(2 * np.pi) * fwhm_to_sigma(fwhm))


def plan_A(x, rho, stage_step=1e-4):
    '''
    One shot per position, variable spacing: shot i is placed where the cumulative number of shots equals i+1/2,
    then rounded to the positioning step stage_step (mm). Returns shot positions, mm.
    '''
    dx = x[1] - x[0]
    Q = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * dx)])
    n = int(np.floor(Q[-1]))
    z = np.interp(np.arange(n) + 0.5, Q, x)
    return np.round(z / stage_step) * stage_step


def plan_B(x, rho, d=0.005):
    '''
    Fixed grid of positions with spacing d (mm), integer number of shots per position (error diffusion).
    Returns (shot positions with repeats, unique positions, number of shots at each position).
    '''
    grid = np.arange(x[0], x[-1] + d / 2, d)
    want = np.interp(grid, x, rho) * d
    counts = np.zeros(len(grid), dtype=int)
    err = 0.0
    for i, w in enumerate(want):
        c = max(int(np.round(w + err)), 0)
        err += w - c
        counts[i] = c
    return np.repeat(grid, counts), grid[counts > 0], counts[counts > 0]


def make_plan(x, FSR_Hz, l, pedestal, kind='A', d=0.005, stage_step=1e-4, fwhm=SHOT_FWHM,
              response=None, n=1.444, R_0=62.5e-3, shot_period=SHOT_PERIOD_S):
    '''
    Shot plan for a target 'pedestal + parabola' with a given axial FSR, centred at z=0.

    x          - uniform grid, mm, covering the parabola (|z| <= l/2);
    FSR_Hz     - target axial FSR, Hz; with l it defines the depth (required_depth), depth ~ l^2 FSR^2;
                 pedestal + depth must stay below the saturation of the response;
    l          - full width of the parabola, mm;
    pedestal   - uniform level under the parabola, nm (~0.3 nm keeps the shot spacing at the edges <~ FWHM);
    kind       - 'A': one shot per position, variable spacing, rounded to stage_step (mm);
                 'B': fixed grid with spacing d (mm), several shots per position;
    fwhm       - single-shot FWHM assumed for planning, mm;
    response   - ShotResponse (default: modification_response/shot_response.csv);
    n, R_0     - refractive index and fiber radius (mm) for the depth.
    Returns (shots: positions of all shots sorted left to right, mm; T: target ERV on x, nm; info: dict).
    '''
    response = response or default_response()
    depth = required_depth(FSR_Hz, l, n, R_0)
    T = target_erv(x, depth, l, pedestal)
    rho = shot_density(x, T, fwhm, response)
    if kind == 'A':
        shots = plan_A(x, rho, stage_step)
        positions, counts = np.unique(shots, return_counts=True)
    else:
        shots, positions, counts = plan_B(x, rho, d)
    info = dict(FSR_MHz=FSR_Hz / 1e6, l_mm=l, depth_nm=depth, pedestal_nm=pedestal,
                kind=kind, n_shots=len(shots), n_positions=len(positions),
                max_shots_per_position=int(counts.max()),
                min_spacing_mm=float(np.min(np.diff(positions))) if len(positions) > 1 else np.nan,
                max_spacing_mm=float(np.max(np.diff(positions))) if len(positions) > 1 else np.nan,
                time_h=len(shots) * shot_period / 3600)
    return shots, T, info


# =============================================================================
# Export of the plan
# =============================================================================
def plan_steps(shots, n_passes=1, approach_mm=0.1):
    '''
    Steps of the stage in the order of execution: before every pass an approach move (no shot) approach_mm to
    the left of its first shot, then the shots of the pass left to right.
    Returns (z of every step, mm; fire flags 1/0; pass numbers from 1).
    '''
    shots = np.asarray(shots, dtype=float)
    pass_id, t_rank = writing_order(len(shots), n_passes)
    order = np.argsort(t_rank)
    z, p = shots[order], pass_id[order] + 1
    zs, fire, ps = [], [], []
    for i in range(len(z)):
        if i == 0 or p[i] != p[i - 1]:
            zs.append(z[i] - approach_mm), fire.append(0), ps.append(p[i])
        zs.append(z[i]), fire.append(1), ps.append(p[i])
    return np.array(zs), np.array(fire), np.array(ps)


def save_plan_csv(fname, shots, n_passes=1, z_origin_mm=0.0, shot_period=SHOT_PERIOD_S, approach_mm=0.1,
                  header_info=None):
    '''
    Save the plan for a stage program: one row per step, in the order of execution ('#' lines - parameters).
    Columns: step, fire (1 - move and shoot, 0 - approach move only), pass, shot (0 for approach rows),
             stage_position_mm (= z_origin_mm + z), z_mm (relative to the parabola centre), time_s (nominal).
    '''
    z, fire, p = plan_steps(shots, n_passes, approach_mm)
    shot_no = np.cumsum(fire) * fire
    t = (np.cumsum(fire) - fire) * shot_period
    rows = np.column_stack([np.arange(1, len(z) + 1), fire, p, shot_no, z_origin_mm + z, z, t])
    lines = ['# CO2 shot plan (SNAP modification_model)']
    for k, v in (header_info or {}).items():
        lines.append('# {} = {}'.format(k, v))
    lines.append('# n_shots = {}, n_passes = {}, z_origin_mm = {}, shot_period_s = {}, approach_mm = {}'.format(
        int(fire.sum()), n_passes, z_origin_mm, shot_period, approach_mm))
    lines.append('# fire=1: move and shoot; fire=0: approach move without shot (every pass goes left to right)')
    lines.append('step,fire,pass,shot,stage_position_mm,z_mm,time_s')
    with open(fname, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
        np.savetxt(fh, rows, delimiter=',', fmt=['%d', '%d', '%d', '%d', '%.5f', '%.5f', '%.1f'])
    return fname


def _ims_anneal_line(power, speed, start, stop, repeats=1):
    '''
    Anneal line of *.ims: power, speed, start, stop, repeats. Values that do not fit the ImpulseMaker fields
    raise ValueError: the program would silently replace them by the nearest allowed ones.
    '''
    for name, v, lo, hi, dec in (('power', power, 0, 99.9, 1), ('speed', speed, 0.01, 99.99, 2),
                                 ('start', start, 10, 140, 1), ('stop', stop, 10, 150, 1),
                                 ('repeats', repeats, 1, 99, 0)):
        if not lo <= v <= hi or abs(v - round(v, dec)) > 1e-9:
            raise ValueError('anneal {} = {}: ImpulseMaker takes {}...{}, {} decimal(s)'.format(name, v, lo, hi, dec))
    return '{} {} {} {} {}'.format(float(power), float(speed), float(start), float(stop), int(repeats))


def save_plan_ims(fname, shots, laser_power, open_time_ms=100, period_ms=1000, n_passes=1, z_origin_mm=0.0,
                  approach_mm=0.1, comment_lines=None, anneal=None):
    '''
    Save the same plan in the ImpulseMaker savefile format (*.ims), mode 'Point by point':
    every row is one shot (N=1) or an approach move (N=0), coordinates in mm.
    'Slice by slice' must NOT be used with this file: it re-sorts the rows and alternates the direction.
    laser_power  - value of the ImpulseMaker power box (as in its calibration);
    open_time_ms - shutter open time, ms; period_ms - shutter period per shot, ms (stage move time on top).
    anneal       - pre-annealing for the "Fiber annealing" box: dict(power (power box value), speed (mm/s),
                   start, stop (stage coordinates, mm), repeats). None - zeros are written, as before.
                   ImpulseMaker reads start, stop and repeats since V. 2.7; it does not start the annealing itself.
    '''
    anneal_line = '0.0 0.0' if anneal is None else _ims_anneal_line(**anneal)
    z, fire, p = plan_steps(shots, n_passes, approach_mm)
    xs = z_origin_mm + z
    code = ['# CO2 shot plan (SNAP modification_model),',
            '# {} shots, {} passes, approach {} mm; rows with N=0 are approach moves.'.format(
                int(fire.sum()), n_passes, approach_mm)]
    code += ['# ' + c for c in (comment_lines or [])]
    code += ['f = 0']
    with open(fname, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('{}\n'.format(len(xs)))
        fh.write('{} {} {}\n'.format(float(laser_power), int(open_time_ms), int(period_ms)))
        fh.write('Point by point\n')
        fh.write(anneal_line)
        for x_, n_ in zip(xs, fire):
            fh.write('\n{:.5f}\t{}'.format(x_, n_))
        fh.write('\n')
        fh.write('{:.5f} {:.5f} {}\n'.format(xs.min(), xs.max(), 0.01))
        fh.write('{}\n'.format(len(code)))
        fh.write('\n'.join(code))
    return fname


# =============================================================================
# Analysis with SNAP_model
# =============================================================================
def make_SNAP(x, ERV, wavelengths=None, lambda_0=1550.0, R_0=62.5e-3, n=1.444, **kwargs):
    '''SNAP_model.SNAP object for the profile (convenience wrapper). x, R_0 in mm, ERV in nm.'''
    return SNAP_model.SNAP(x, ERV, wavelengths, lambda_0=lambda_0, R_0=R_0, refractive_index=n, **kwargs)


def analyse_modes(snap, region, FSR_target=None, tol=0.10, n_work=10, loc_threshold=0.99):
    '''
    Modes of a SNAP object (find_modes is called if needed) localized in region=(z1, z2), mm:
    a mode is localized if >= loc_threshold of |Z|^2 is inside region.
    Returns dict:
      FSR_MHz      - FSR_q between consecutive modes (SNAP.get_FSR), MHz;
      localized    - bool per mode; centres - mode centres, mm;
      confined     - the first n_work+1 modes are localized;
      max_dev      - max |FSR_q/FSR_target - 1| over q < n_work (if FSR_target is given);
      ok           - confined and max_dev <= tol;
      n_in_tolerance - number of consecutive modes from q=0 that are localized with all FSR_q within ±tol.
    '''
    if snap.mode_wavelengths is None:
        snap.find_modes()
    x = snap.x
    P = snap.mode_distribs ** 2
    P = P / P.sum(1)[:, None]
    inside = (x >= region[0]) & (x <= region[1])
    loc = P[:, inside].sum(1) >= loc_threshold
    FSR = snap.get_FSR() * 1e3  # GHz -> MHz
    res = dict(FSR_MHz=FSR, localized=loc, centres=(P * x[None, :]).sum(1),
               confined=bool(len(loc) > n_work and np.all(loc[:n_work + 1])))
    if FSR_target is not None:
        dev = FSR / (FSR_target / 1e6) - 1
        res['max_dev'] = float(np.max(np.abs(dev[:n_work]))) if len(dev) >= n_work else np.nan
        res['ok'] = bool(res['confined'] and res['max_dev'] <= tol)
        n_ok = 0
        for q in range(len(dev)):
            if not (loc[q] and loc[q + 1]) or abs(dev[q]) > tol:
                break
            n_ok += 1
        res['n_in_tolerance'] = n_ok + 1 if n_ok else 0
    return res


# =============================================================================
# Calibration of the saturation curve from a measured spectrogram ("staircase", CO2_modification.md, 3.1)
# =============================================================================
# rho   - linear shot density: shots per mm of fiber, summed over all passes (1/mm);
# rho_0 - characteristic density of the saturation ERV(rho) = R_s*(1 - exp(-rho/rho_0)), 1/mm:
#         at rho = rho_0 the ERV reaches 1 - 1/e = 63 % of R_s. Small rho: ERV ~ (R_s/rho_0)*rho,
#         i.e. every shot adds an ERV "area" R_s/rho_0 (nm*mm) along the fiber.
# Uniform density rho gives the local dose D = rho*sqrt(2*pi)*sigma (in "shots into one point"),
# so N_0 = rho_0*sqrt(2*pi)*sigma (sigma of the single-shot dose, SHOT_FWHM). make_plan uses the same SHOT_FWHM,
# so the plan does not depend on its exact value.

def density_to_dose(rho, fwhm=SHOT_FWHM):
    '''Local dose (in "shots into one point") of a uniform shot density rho (shots per mm).'''
    return np.asarray(rho, dtype=float) * np.sqrt(2 * np.pi) * fwhm_to_sigma(fwhm)


def load_spectrogram(fname):
    '''
    Spectrogram saved by the lab acquisition (*.SNAP, a pickle of Scripts.SNAP_experiment.SNAP).
    Only numpy arrays and plain values are unpickled; the lab class itself is not imported.
    Returns dict(wavelengths (nm), z (mm, along the scan axis, sorted), signal (n_wavelengths x n_z),
                 axis_key, R_0 (mm), n, date).
    '''
    import importlib
    import pickle

    class _Stub:
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {'state': state})

    allowed = {('numpy', 'ndarray'), ('numpy', 'dtype')}
    for mod in ('numpy.core.multiarray', 'numpy._core.multiarray'):
        allowed |= {(mod, '_reconstruct'), (mod, 'scalar')}
    for mod in ('numpy.core.numeric', 'numpy._core.numeric'):
        allowed.add((mod, '_frombuffer'))

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return getattr(importlib.import_module(module), name)
            if module.startswith('Scripts') or module.startswith('SNAP'):
                return type(name, (_Stub,), {})
            raise pickle.UnpicklingError('not allowed in a spectrogram file: {}.{}'.format(module, name))

    with open(fname, 'rb') as fh:
        d = _Unpickler(fh).load().__dict__
    axis = d.get('axis_key', 'Z')
    z = np.asarray(d['positions'], dtype=float)[:, d['axes_dict'][axis]] / 1000.0  # um -> mm
    order = np.argsort(z)
    return dict(wavelengths=np.asarray(d['wavelengths'], dtype=float), z=z[order],
                signal=np.asarray(d['signal'], dtype=float)[:, order], axis_key=axis,
                R_0=float(d.get('R_0', 62.5)) * 1e-3, n=float(d.get('refractive_index', 1.444)),
                date=d.get('date'))


def find_mode_families(wavelengths, signal, n_families=5, min_separation=0.15, wl_range=None):
    '''
    Wavelengths (nm) of the strongest resonance families: dips of the spectrum averaged along the scan.
    min_separation (nm) - minimal distance between families; wl_range=(min, max) limits the search.
    '''
    from scipy.signal import find_peaks
    spec = np.median(signal, axis=1)
    dl = np.median(np.diff(wavelengths))
    trend = np.convolve(spec, np.ones(201) / 201, mode='same')  # slow envelope of the spectrum
    depth = trend - spec
    if wl_range is not None:
        depth[(wavelengths < wl_range[0]) | (wavelengths > wl_range[1])] = 0
    depth[:100], depth[-100:] = 0, 0
    peaks, props = find_peaks(depth, prominence=0, distance=max(int(min_separation / dl), 1))
    best = peaks[np.argsort(props['prominences'])[::-1][:n_families]]
    return np.sort(wavelengths[best])


def cutoff_traces(wavelengths, signal, families, window=(-0.03, 0.16), percentile=3.0):
    '''
    Resonance cutoff along the scan for every family: for each position, the longest wavelength within
    [family + window[0], family + window[1]] (nm) where the detrended signal is below its `percentile`.
    The window must cover the largest expected shift. Returns array (n_families x n_z), nm (NaN - not found).
    '''
    from scipy.ndimage import median_filter
    D = signal - np.median(signal, axis=1, keepdims=True)
    D = D - np.median(D, axis=0, keepdims=True)
    out = np.full((len(families), signal.shape[1]), np.nan)
    for k, f in enumerate(families):
        m = (wavelengths > f + window[0]) & (wavelengths < f + window[1])
        w, d = wavelengths[m], median_filter(D[m], size=(1, 3))
        thr = np.percentile(d, percentile)
        below = d < thr
        has = below.any(axis=0)
        last = len(w) - 1 - np.argmax(below[::-1], axis=0)
        out[k, has] = w[last[has]]
    return out


def _staircase_score(z, r, z_start, direction, densities, step_length, trim):
    # mean squared residual of the model "step levels inside, zero outside" over the whole scan
    # (only `trim` at both ends of the staircase is skipped); +inf if the levels do not grow with the density
    n_steps = len(densities)
    ends = z_start + direction * step_length * np.arange(n_steps + 1)
    lo, hi = min(ends[0], ends[-1]), max(ends[0], ends[-1])
    if lo < z[0] or hi > z[-1]:
        return np.inf, None
    ok = np.isfinite(r)
    levels, res, cnt = [], 0.0, 0
    for i in range(n_steps):
        a, b = sorted((ends[i], ends[i + 1]))
        sel = (z > a + trim) & (z < b - trim) & ok
        if sel.sum() < 3:
            return np.inf, None
        lv = np.median(r[sel])
        levels.append(lv)
        res += np.sum((r[sel] - lv) ** 2)
        cnt += sel.sum()
    levels = np.array(levels)
    if np.any(np.diff(levels[np.argsort(densities)]) <= 0):
        return np.inf, None
    outside = ((z < lo - trim) | (z > hi + trim)) & ok
    res += np.sum(r[outside] ** 2)
    cnt += outside.sum()
    return res / max(cnt, 1), levels


def staircase_levels(z, traces, densities, step_length, z_start=None, direction=None, trim=0.06,
                     margin=0.4, gap=0.15, families=None, n=1.444, R_0=62.5e-3):
    '''
    ERV of every step of a written staircase.

    z, traces      - scan positions (mm) and cutoff traces (n_families x n_z, nm) from cutoff_traces;
    densities      - planned shots per mm of every step, in the order of writing (lowest first);
    step_length    - mm; z_start - spectrogram position of the start of the first step (None - found
                     automatically), direction - +1 if the steps go towards larger z, -1 otherwise (None - auto);
    trim           - mm cut at both ends of every step when taking its level;
    margin, gap    - background is taken between gap and margin (mm) outside the staircase
                     (the gap skips the edge features of the writing); the staircase is located by the best fit of
                     "step levels inside, background outside" over the whole scan, other modifications in the scan
                     only add a constant;
    families       - wavelengths of the families (nm) for the ERV conversion (default: median of each trace).
    ERV = dlambda*n*R_0/lambda (convention of SNAP_model).
    Returns dict(z_start, direction, z_end, levels_nm (n_families x n_steps), erv_nm (median over families),
                 spread_nm (SD over families), baseline_nm (per family), shift_nm (median ERV trace along z)).
    '''
    traces = np.atleast_2d(np.asarray(traces, dtype=float))
    n_steps = len(densities)
    lam = np.nanmedian(traces, axis=1) if families is None else np.asarray(families, dtype=float)
    k = n * R_0 * 1e6 / lam  # nm of ERV per nm of wavelength shift (R_0 in mm -> nm)

    def erv_trace(base):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # positions where no family has a cutoff -> NaN
            return np.nanmedian((traces - base[:, None]) * k[:, None], axis=0)

    base = np.nanpercentile(traces, 30, axis=1)  # provisional background: the staircase is higher
    for _ in range(2):  # locate with the provisional background, then again with the background outside it
        r = erv_trace(base)
        best = None
        for d in ([direction] if direction else [1, -1]):
            for zs in ([z_start] if z_start is not None else z):
                score, _ = _staircase_score(z, r, zs, d, np.asarray(densities, dtype=float), step_length, trim)
                if best is None or score < best[0]:
                    best = (score, zs, d)
        if best is None or not np.isfinite(best[0]):
            raise ValueError('staircase does not fit into the scan; set z_start/direction or a smaller margin')
        _, zs, d = best
        lo, hi = sorted((zs, zs + d * step_length * n_steps))
        out = ((z > lo - margin) & (z < lo - gap)) | ((z > hi + gap) & (z < hi + margin))
        base = np.nanmedian(traces[:, out], axis=1)
    edges = zs + d * step_length * np.arange(n_steps + 1)
    levels = np.full((len(traces), n_steps), np.nan)
    for i in range(n_steps):
        a, b = sorted((edges[i], edges[i + 1]))
        sel = (z > a + trim) & (z < b - trim)
        levels[:, i] = np.nanmedian((traces[:, sel] - base[:, None]) * k[:, None], axis=1)
    return dict(z_start=float(zs), direction=int(d), z_end=float(edges[-1]), levels_nm=levels,
                erv_nm=np.nanmedian(levels, axis=0), spread_nm=np.nanstd(levels, axis=0),
                baseline_nm=base, shift_nm=erv_trace(base))


def fit_saturation_density(densities, erv):
    '''
    Fit ERV = R_s*(1 - exp(-rho/rho_0)) to step levels. densities - shots per mm, erv - nm.
    Returns dict(R_s, rho_0, R_s_err, rho_0_err, residuals) (nm, 1/mm).
    '''
    rho, y = np.asarray(densities, dtype=float), np.asarray(erv, dtype=float)
    f = lambda r, A, r0: A * (1 - np.exp(-r / r0))
    p, cov = curve_fit(f, rho, y, p0=[1.2 * y.max(), rho.max() / 2])
    e = np.sqrt(np.diag(cov))
    return dict(R_s=float(p[0]), rho_0=float(p[1]), R_s_err=float(e[0]), rho_0_err=float(e[1]),
                residuals=y - f(rho, *p))


def save_staircase_response(fname, densities, erv, fwhm=SHOT_FWHM, header_lines=()):
    '''
    Save step levels as a ShotResponse csv: N_shots = local dose of each step in "shots into one point"
    (density_to_dose with the same fwhm that make_plan uses), dReff_nm = ERV of the step; (0, 0) added.
    '''
    D = np.r_[0.0, density_to_dose(densities, fwhm)]
    y = np.r_[0.0, np.asarray(erv, dtype=float)]
    lines = ['# CO2 shot response from a staircase calibration (SNAP modification_model)',
             '# N_shots = local dose in "shots into one point" = rho*sqrt(2*pi)*sigma, SHOT_FWHM = {} mm'.format(fwhm)]
    lines += ['# ' + h for h in header_lines]
    with open(fname, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\nN_shots,dReff_nm\n')
        np.savetxt(fh, np.column_stack([D, y]), delimiter=',', fmt=['%.3f', '%.4f'])
    return fname
