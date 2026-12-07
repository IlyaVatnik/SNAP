# -*- coding: utf-8 -*-
"""
Example of SNAP.modification_model. Laser power fluctuations in time and writing in several passes.

Measured CO2 laser power fluctuations (modification_response/laser_power_2021-06-13, mm.laser_power_stats):
std ~0.5 % at 6.8 W, correlation time ~60 s. The dose of a shot changes by power_sensitivity x (relative power
change), power_sensitivity ~35 from SNAP_ThermalModel (realistic 25-40). Written in one pass, the fluctuations turn
into an error of the profile along z. Written in n interleaved passes (each pass = the whole parabola with 1/n of the
dose), every point gets shots made at different times and the fluctuations partly average out.
A rigid shift of every pass (re-positioning of the sample) is included.

Part 1: measured power noise, power_sensitivity 35 and 25.
Part 2: which power stability is needed (power_sensitivity 35).
Baseline: plan A (0.1 μm), pedestal 0.3 nm; 30 MHz: l = 10 mm on 12 mm; 60/90 MHz: l = 8 mm on 10 mm. No tilt.
Output: results_passes.json, figures/passes.png
"""
import json
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from SNAP import modification_model as mm
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
    import modification_model as mm

rng = np.random.default_rng(3)
N_SAMPLES = 30
N_WORK = 10      # criterion: FSR_q, q = 0..9, within ±10 % (modes q = 0..10)
PEDESTAL = 0.3
CASES = {30: (30e6, 10.0, 12.0), 60: (60e6, 8.0, 10.0), 90: (90e6, 8.0, 10.0)}  # FSR, l (mm), sample (mm)
COMMON = dict(power_corr_time=mm.LASER_POWER_CORR_TIME, shot_period=1.1, pass_pos_error=5e-3)  # mm
PART1 = [dict(power_drift=mm.LASER_POWER_STD, power_sensitivity=35),
         dict(power_drift=mm.LASER_POWER_STD, power_sensitivity=25),
         dict(power_drift=mm.LASER_POWER_STD, power_sensitivity=35, pos_error=0.5e-3, pass_amp_error=0.02)]
PASSES1 = [1, 2, 4, 8, 16, 32, 64]
PART2 = [dict(power_drift=s, power_sensitivity=35) for s in [0.002, 0.001, 0.0005, 0.0002]]
PASSES2 = [1, 4, 8, 16, 32, 64]

plans = {}
for k, (F, l, L) in CASES.items():
    x = mm.make_grid(L=L, dx=0.005)
    shots, T, info = mm.make_plan(x, F, l, PEDESTAL)
    plans[k] = (x, shots, info)


def label(sc):
    s = 'σP = %g %%, S = %g' % (100 * sc['power_drift'], sc['power_sensitivity'])
    if sc.get('pos_error'):
        s += ', выстрел ±%g мкм' % (sc['pos_error'] * 1e3)
    if sc.get('pass_amp_error'):
        s += ', доза прохода ±%g %%' % (100 * sc['pass_amp_error'])
    return s


def run(scan, passes, part):
    out = []
    t0 = time.time()
    for sc in scan:
        for n in passes:
            row = dict(sc, n_passes=n, label=label(sc), part=part)
            for k, (F, l, L) in CASES.items():
                x, shots, info = plans[k]
                res = []
                for _ in range(N_SAMPLES):
                    z, w, t = mm.apply_writing_errors(shots, n_passes=n, rng=rng, **COMMON, **sc)
                    an = mm.analyse_modes(mm.make_SNAP(x, mm.written_erv(x, z, w)), (-l / 2 - 0.1, l / 2 + 0.1),
                                          F, 0.10, N_WORK)
                    res.append((an['ok'], an['n_in_tolerance'], an['max_dev'] if an['confined'] else np.nan))
                ok, Nok, dev = (np.array(v, dtype=float) for v in zip(*res))
                row[str(k)] = dict(P_ok=float(ok.mean()), N_ok_median=float(np.median(Nok)),
                                   max_dev_median=float(np.nanmedian(dev)) if np.any(np.isfinite(dev)) else None,
                                   time_per_pass_min=info['time_h'] * 60 / n)
            out.append(row)
            print('%-50s passes=%2d  ' % (row['label'], n) + '  '.join(
                '%d МГц: P=%.2f N=%3.0f dev=%s' % (
                    k, row[str(k)]['P_ok'], row[str(k)]['N_ok_median'],
                    '%4.0f%%' % (100 * row[str(k)]['max_dev_median']) if row[str(k)]['max_dev_median'] is not None
                    else '   - ') for k in CASES), '[%.0f s]' % (time.time() - t0), flush=True)
    return out


out = run(PART1, PASSES1, 1) + run(PART2, PASSES2, 2)

with open(os.path.join(HERE, 'results_passes.json'), 'w', encoding='utf-8') as fh:
    json.dump(dict(common=COMMON, pedestal=PEDESTAL, n_samples=N_SAMPLES, n_work=N_WORK,
                   cases={k: dict(FSR_MHz=v[0] / 1e6, l_mm=v[1], sample_mm=v[2],
                                  n_shots=plans[k][2]['n_shots'], time_h=plans[k][2]['time_h'])
                          for k, v in CASES.items()},
                   results=out), fh, ensure_ascii=False, indent=1)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, k in zip(axs, CASES):
    for sc in PART1 + PART2:
        rows = [r for r in out if r['label'] == label(sc)]
        ax.plot([r['n_passes'] for r in rows], [r[str(k)]['P_ok'] for r in rows], 'o-' if sc in PART2 else 's--',
                label=label(sc))
    ax.set_xscale('log', base=2)
    ax.set_xlabel('число проходов')
    ax.set_title('%d МГц, %d выстрелов' % (k, plans[k][2]['n_shots']))
axs[0].set_ylabel('доля реализаций: FSR_q (q=0..9) в ±10 %')
axs[0].legend(fontsize=7)
fig.suptitle('Колебания мощности лазера (время корреляции %g с), сдвиг прохода ±5 мкм, 1.1 с на выстрел'
             % mm.LASER_POWER_CORR_TIME)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'figures', 'passes.png'), dpi=120)
