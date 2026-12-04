# -*- coding: utf-8 -*-
"""
Laser power drift in time and writing in several passes.

The CO2 laser power drifts by ~1 % on a ~10 min time scale; the dose of a shot changes by
power_sensitivity × (relative power change). Written in one pass (left to right), the drift turns into a
smooth error of the profile along z, which is exactly what spoils the FSR. Written in n interleaved passes
(each pass = the whole parabola with 1/n of the dose, much shorter than the drift time), every pass is a
uniformly scaled parabola and the drift averages out. The price is re-positioning of the sample between passes;
a rigid shift of a pass (pass_pos_error) is included.

Baseline: plan A (0.1 μm), pedestal 0.3 nm; 30 MHz: l = 10 mm on 12 mm; 60/90 MHz: l = 8 mm on 10 mm. No tilt.
Output: results_passes.json, figures/passes.png
"""
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shot_model import (make_grid, written_erv, solve_modes, apply_writing_errors, count_modes_in_tolerance,
                        N_REF, R_0, LAMBDA_0, C_LIGHT)
from write_plan import make_plan

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)
N_SAMPLES = 30
N_WORK = 10      # criterion: modes q = 0..10 (10 FSRs) within ±10 %
PEDESTAL = 0.3
CASES = {30: (30e6, 10000.0, 12000.0), 60: (60e6, 8000.0, 10000.0), 90: (90e6, 8000.0, 10000.0)}
POWER = dict(power_drift=0.01, power_corr_time=600.0, shot_period=1.1)
PASSES = [1, 2, 4, 8, 16, 32, 64]
SCAN = [dict(power_sensitivity=5, pass_pos_error=0.0),
        dict(power_sensitivity=5, pass_pos_error=5.0),
        dict(power_sensitivity=10, pass_pos_error=5.0),
        dict(power_sensitivity=5, pass_pos_error=5.0, pos_error=0.5, pass_amp_error=0.02)]

plans = {}
for k, (F, l, L) in CASES.items():
    x = make_grid(L=L, dx=5.0)
    shots, T, info = make_plan(x, F, l, PEDESTAL)
    n_est = info['depth_nm'] / (N_REF * R_0 * 1e3 * F / (C_LIGHT / (LAMBDA_0 * 1e-9)))
    plans[k] = (x, shots, info, int(1.5 * n_est) + 20)


def label(sc):
    s = 'S=%g, сдвиг прохода %g мкм' % (sc['power_sensitivity'], sc['pass_pos_error'])
    if sc.get('pos_error'):
        s += ', выстрел ±%g мкм' % sc['pos_error']
    if sc.get('pass_amp_error'):
        s += ', доза прохода ±%g %%' % (100 * sc['pass_amp_error'])
    return s


out = []
t0 = time.time()
for sc in SCAN:
    for n in PASSES:
        row = dict(sc, n_passes=n, label=label(sc))
        for k, (F, l, L) in CASES.items():
            x, shots, info, n_modes = plans[k]
            Nok = []
            for _ in range(N_SAMPLES):
                z, w, t = apply_writing_errors(shots, n_passes=n, rng=rng, **POWER, **sc)
                f, V = solve_modes(x, written_erv(x, z, w), n_modes)
                Nok.append(count_modes_in_tolerance(x, f, V, (-l / 2 - 100, l / 2 + 100), F))
            Nok = np.array(Nok)
            row[str(k)] = dict(P_ok=float(np.mean(Nok >= N_WORK + 1)), N_ok_median=float(np.median(Nok)),
                               time_per_pass_min=info['time_h'] * 60 / n)
        out.append(row)
        print('%-62s passes=%2d  ' % (row['label'], n) + '  '.join(
            '%d МГц: P=%.2f N=%3.0f' % (k, row[str(k)]['P_ok'], row[str(k)]['N_ok_median']) for k in CASES),
            '[%.0f s]' % (time.time() - t0), flush=True)

with open(os.path.join(HERE, 'results_passes.json'), 'w', encoding='utf-8') as fh:
    json.dump(dict(power=POWER, pedestal=PEDESTAL, n_samples=N_SAMPLES, n_work=N_WORK,
                   cases={k: dict(FSR_MHz=v[0] / 1e6, l_mm=v[1] / 1e3, sample_mm=v[2] / 1e3,
                                  n_shots=plans[k][2]['n_shots'], time_h=plans[k][2]['time_h'])
                          for k, v in CASES.items()},
                   results=out), fh, ensure_ascii=False, indent=1)

fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, k in zip(axs, CASES):
    for sc in SCAN:
        rows = [r for r in out if r['label'] == label(sc)]
        ax.plot([r['n_passes'] for r in rows], [r[str(k)]['P_ok'] for r in rows], 'o-', label=label(sc))
    ax.set_xscale('log', base=2)
    ax.set_xlabel('число проходов')
    ax.set_title('%d МГц, %d выстрелов' % (k, plans[k][2]['n_shots']))
axs[0].set_ylabel('доля реализаций: FSR_q (q=0..9) в ±10 %')
axs[0].legend(fontsize=7)
fig.suptitle('Дрейф мощности 1 % / 10 мин, 1.1 с на выстрел')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'figures', 'passes.png'), dpi=120)
