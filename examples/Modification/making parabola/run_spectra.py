# -*- coding: utf-8 -*-
"""
Tasks 2-5 of README.md (ТЗ):
  1) analytic vs numerical FSR for an ideal parabola;
  2) shot plans (A, B) and spectra of the written profiles;
  3) fiber tilt 0..±2 nm/10 mm WITHOUT compensation;
  4) sensitivity to the writing model (plan with 'dose', reality 'additive').
Outputs: figures/*.png, results_spectra.json
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shot_model import (make_grid, required_depth, harmonic_FSR, target_erv, fiber_tilt, written_erv,
                        solve_modes, analyse_modes, R_S, N_0, FIRST_SHOT_ERV, C_LIGHT, LAMBDA_0, R_0, N_REF)
from write_plan import make_plan

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)

FSRS = [30e6, 60e6, 90e6]
L_BASE = 8000.0      # μm, parabola width (baseline)
PEDESTAL = 0.3       # nm
N_WORK = 10          # number of FSRs (modes q=0..10) in the working range
TOL = 0.10           # FSR tolerance
TILTS = [-2, -1, -0.5, 0, 0.5, 1, 2]  # nm per 10 mm
# (kind, kwargs); the first one is the baseline used for tilt study
PLAN_VARIANTS = [('A', dict(stage_step=0.1)), ('A', dict(stage_step=1.0)),
                 ('B', dict(d=20.0)), ('B', dict(d=5.0))]
BASE_PLAN = dict(kind='A', stage_step=0.1)
x = make_grid(dx=5.0)
results = {}


def fsr_stats(an, target):
    if len(an['FSR']) == 0:
        return dict(ok=False, confined=False, max_dev=None, mean_dev=None)
    dev = an['FSR'] / target - 1
    return dict(ok=bool(an['ok_confined'] and np.max(np.abs(dev)) <= TOL), confined=bool(an['ok_confined']),
                max_dev=float(np.max(np.abs(dev))), mean_dev=float(np.mean(an['FSR']) / target - 1))


def region(l):
    return (-l / 2 - 100, l / 2 + 100)


# -----------------------------------------------------------------------------
# 1) ideal parabola: analytic vs numeric
# -----------------------------------------------------------------------------
tab = []
for F in FSRS:
    for l in [3000.0, 5000.0, 8000.0]:
        depth = required_depth(F, l)
        T = target_erv(x, depth, l, PEDESTAL)
        f, V = solve_modes(x, T, 30)
        an = analyse_modes(x, f, V, region(l), N_WORK)
        tab.append(dict(FSR_MHz=F / 1e6, l_mm=l / 1e3, depth_nm=depth,
                        FSR_num_MHz=[float(v) for v in an['FSR'][:N_WORK] / 1e6]))
results['ideal'] = tab
print('ideal parabola:')
for t in tab:
    print('  %2.0f MHz l=%.0f mm depth=%.3f nm  FSR q0..: %.3f .. %.3f MHz' % (
        t['FSR_MHz'], t['l_mm'], t['depth_nm'], t['FSR_num_MHz'][0], t['FSR_num_MHz'][-1]))

# -----------------------------------------------------------------------------
# 2) shot plans and spectra of written profiles (no tilt)
# -----------------------------------------------------------------------------
plans = {}
fig, axs = plt.subplots(3, 2, figsize=(11, 9))
for i, F in enumerate(FSRS):
    for kind, kw in PLAN_VARIANTS:
        shots, T, info = make_plan(x, F, L_BASE, PEDESTAL, kind=kind, **kw)
        info.update(kw)
        W = written_erv(x, shots)
        f, V = solve_modes(x, W, 30)
        an = analyse_modes(x, f, V, region(L_BASE), N_WORK)
        st = fsr_stats(an, F)
        info.update(st)
        info['FSR_q_MHz'] = [float(v) for v in an['FSR'] / 1e6]
        info['profile_rms_err_nm'] = float(np.sqrt(np.mean((W - T)[np.abs(x) < L_BASE / 2 - 100] ** 2)))
        name = kind + ('_step%g' % kw['stage_step'] if kind == 'A' else '_d%g' % kw['d'])
        plans['%d_%s' % (F / 1e6, name)] = info
        print('plan %-10s %2.0f MHz: %d shots, %d positions, max %d/pos, %.2f h; FSR dev max %.2f%%; profile rms err %.3f nm' % (
            name, F / 1e6, info['n_shots'], info['n_positions'], info['max_shots_per_position'], info['time_h'],
            100 * st['max_dev'], info['profile_rms_err_nm']))
        if (kind, kw) == PLAN_VARIANTS[0]:
            ax = axs[i, 0]
            ax.plot(x / 1e3, T, 'k--', label='цель')
            ax.plot(x / 1e3, W, 'r', lw=1, label='записано (план A, шаг 0.1 мкм)')
            ax.set_title('FSR %d МГц: %d выстрелов, %d позиций' % (F / 1e6, info['n_shots'], info['n_positions']))
            ax.set_xlabel('z, мм'); ax.set_ylabel('Δr_eff, нм'); ax.legend(fontsize=8)
            ax = axs[i, 1]
            ax.plot(np.arange(len(an['FSR'])), an['FSR'] / 1e6, 'o-')
            ax.axhspan(F / 1e6 * (1 - TOL), F / 1e6 * (1 + TOL), color='g', alpha=0.15, label='±10 %')
            ax.set_xlabel('q'); ax.set_ylabel('FSR_q, МГц'); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'plans_no_tilt.png'), dpi=120)
plt.close(fig)
results['plans'] = plans

# -----------------------------------------------------------------------------
# 3) fiber tilt without compensation
# -----------------------------------------------------------------------------
tilt_res = {}
for l in [5000.0, 8000.0]:
    for C in [0.3, 1.0]:
        for F in FSRS:
            shots, T, info = make_plan(x, F, l, C, **BASE_PLAN)
            W = written_erv(x, shots)
            for a in TILTS:
                E = W + fiber_tilt(x, a)
                f, V = solve_modes(x, E, 60)
                an = analyse_modes(x, f, V, region(l), N_WORK)
                st = fsr_stats(an, F)
                st['z_q0_mm'] = float(an['centres'][0] / 1e3)
                tilt_res['l%d_C%.1f_F%d_a%+.1f' % (l / 1e3, C, F / 1e6, a)] = dict(
                    l_mm=l / 1e3, pedestal=C, FSR_MHz=F / 1e6, tilt=a, **st)
results['tilt'] = tilt_res

print('\ntilt (plan A, 0.1 um): max |FSR dev| over q<%d, %% ; X = modes not confined' % N_WORK)
for l in [5000.0, 8000.0]:
    for C in [0.3, 1.0]:
        for F in FSRS:
            row = []
            for a in TILTS:
                r = tilt_res['l%d_C%.1f_F%d_a%+.1f' % (l / 1e3, C, F / 1e6, a)]
                row.append('   X  ' if not r['confined'] else '%5.1f%s' % (100 * r['max_dev'], ' ' if r['ok'] else '!'))
            print('  l=%d C=%.1f %2d MHz:' % (l / 1e3, C, F / 1e6), ' '.join(row))

# figure: l=8, C=1.0, tilt +2 for each FSR
fig, axs = plt.subplots(2, 3, figsize=(14, 7))
for j, F in enumerate(FSRS):
    shots, T, info = make_plan(x, F, L_BASE, PEDESTAL, **BASE_PLAN)
    W = written_erv(x, shots)
    for i, a in enumerate([0.0, 2.0]):
        ax = axs[i, j]
        E = W + fiber_tilt(x, a)
        f, V = solve_modes(x, E, 12)
        lam = C_LIGHT / f * 1e9
        lev = (lam - LAMBDA_0) / LAMBDA_0 * R_0 * N_REF * 1e3  # mode levels in ERV units, nm
        ds = lev[0] - lev[1]
        ax.plot(x / 1e3, E, 'k', lw=1.2)
        for q in range(10):
            P = V[q] ** 2
            P = P / P.max()
            m = P > 0.01
            ax.plot(x[m] / 1e3, lev[q] + 0.9 * ds * P[m], lw=0.9)
            ax.plot(x[m] / 1e3, lev[q] + 0 * x[m], color='0.6', lw=0.5)
        ax.set_ylim(lev[9] - 4 * ds, E.max() + 3 * ds)
        ax.set_xlim(-4.5, 4.5)
        ax.set_title('FSR %d МГц, наклон %+g нм/10 мм' % (F / 1e6, a), fontsize=10)
        ax.set_xlabel('z, мм'); ax.set_ylabel('Δr_eff, нм')
fig.suptitle('Вершина записанного профиля и первые 10 мод (|ψ|², уровни в единицах Δr_eff); план A, l = 8 мм')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'tilt_2nm_modes.png'), dpi=120)
plt.close(fig)

# -----------------------------------------------------------------------------
# 3b) 30 MHz: wide parabola on a longer sample (sample = l + 2 mm)
# -----------------------------------------------------------------------------
wide = {}
print('\n30 MHz, wide parabola (plan A, C = %.1f nm): max |FSR dev| over q<%d, %%' % (PEDESTAL, N_WORK))
for l in [8000.0, 9000.0, 10000.0, 12000.0, 14000.0, 16000.0]:
    L_s = max(10000.0, l + 2000.0)
    xw = make_grid(L=L_s, dx=5.0)
    shots, T, info = make_plan(xw, 30e6, l, PEDESTAL, **BASE_PLAN)
    W = written_erv(xw, shots)
    row = dict(l_mm=l / 1e3, sample_mm=L_s / 1e3, depth_nm=info['depth_nm'], n_shots=info['n_shots'],
               time_h=info['time_h'])
    txt = []
    for a in TILTS:
        f, V = solve_modes(xw, W + fiber_tilt(xw, a), 80)
        an = analyse_modes(xw, f, V, region(l), N_WORK)
        st = fsr_stats(an, 30e6)
        row['tilt%+.1f' % a] = st
        txt.append('   X  ' if not st['confined'] else '%5.1f%s' % (100 * st['max_dev'], ' ' if st['ok'] else '!'))
    wide['l%d' % (l / 1e3)] = row
    print('  l=%2d mm (sample %2d mm), depth %.2f nm, %4d shots:' % (l / 1e3, L_s / 1e3, info['depth_nm'], info['n_shots']),
          ' '.join(txt))
results['wide_30MHz'] = wide

# -----------------------------------------------------------------------------
# 4) model mismatch: plan for 'dose' model, reality 'additive' (and vice versa)
# -----------------------------------------------------------------------------
mm = {}
for F in FSRS:
    for plan_model, real_model in [('dose', 'additive'), ('additive', 'dose')]:
        shots, T, info = make_plan(x, F, L_BASE, PEDESTAL, model=plan_model, **BASE_PLAN)
        W = written_erv(x, shots, model=real_model)
        f, V = solve_modes(x, W, 30)
        an = analyse_modes(x, f, V, region(L_BASE), N_WORK)
        st = fsr_stats(an, F)
        st['mean_FSR_MHz'] = float(np.mean(an['FSR']) / 1e6) if len(an['FSR']) else None
        st['max_erv_nm'] = float(W.max())
        mm['%d_plan-%s_real-%s' % (F / 1e6, plan_model, real_model)] = st
        print('mismatch %2d MHz plan=%s real=%s: mean FSR %.1f MHz (%+.1f%%), max ERV %.2f nm' % (
            F / 1e6, plan_model, real_model, st['mean_FSR_MHz'], 100 * st['mean_dev'], st['max_erv_nm']))
results['model_mismatch'] = mm
results['params'] = dict(R_s=R_S, N_0=N_0, first_shot_nm=FIRST_SHOT_ERV, l_base_mm=L_BASE / 1e3,
                         pedestal_nm=PEDESTAL, n_work=N_WORK, tol=TOL, dx_um=float(x[1] - x[0]))

with open(os.path.join(HERE, 'results_spectra.json'), 'w', encoding='utf-8') as fh:
    json.dump(results, fh, ensure_ascii=False, indent=1)
