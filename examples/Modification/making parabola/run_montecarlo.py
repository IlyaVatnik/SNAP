# -*- coding: utf-8 -*-
"""
Example of SNAP.modification_model, task 6 of README.md (ТЗ): tolerances by Monte Carlo.
Baseline: plan A (stage step 0.1 μm), pedestal 0.3 nm, 'dose' writing model, single pass;
30 MHz: l = 10 mm on a 12 mm sample, 60 and 90 MHz: l = 8 mm on a 10 mm sample.
Laser power drift in time and multi-pass writing: see run_passes.py.
Noise scenarios:
  - independent per-shot amplitude noise (multiplicative on the dose of each shot);
  - independent position jitter of each shot;
  - correlated (slow) drift of the shot amplitude along z with correlation length Lc;
  - combinations + random fiber tilt.
Criterion: all FSR_q (q = 0..9) of the first 10 localized modes within ±10 % of the target, modes confined.
Outputs: results_montecarlo.json, figures/montecarlo.png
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

rng = np.random.default_rng(1)

FSRS = [30e6, 60e6, 90e6]
CASES = {30e6: (10000.0, 12000.0), 60e6: (8000.0, 10000.0), 90e6: (8000.0, 10000.0)}  # FSR: (l, sample)
PEDESTAL = 0.3
N_WORK = 10
TOL = 0.10
N_SAMPLES = 100

SCENARIOS = [
    dict(name='амплитуда, независимо, 1 %', amp=0.01),
    dict(name='амплитуда, независимо, 2 %', amp=0.02),
    dict(name='амплитуда, независимо, 5 %', amp=0.05),
    dict(name='амплитуда, независимо, 10 %', amp=0.10),
    dict(name='амплитуда, независимо, 30 %', amp=0.30),
    dict(name='позиция, 0.5 мкм', pos=0.5),
    dict(name='позиция, 1 мкм', pos=1.0),
    dict(name='позиция, 2 мкм', pos=2.0),
    dict(name='позиция, 5 мкм', pos=5.0),
    dict(name='дрейф 0.5 %, Lc = 1 мм', drift=0.005, Lc=1000.0),
    dict(name='дрейф 1 %, Lc = 1 мм', drift=0.01, Lc=1000.0),
    dict(name='дрейф 2 %, Lc = 1 мм', drift=0.02, Lc=1000.0),
    dict(name='дрейф 10 %, Lc = 0.2 мм', drift=0.10, Lc=200.0),
    dict(name='дрейф 10 %, Lc = 1 мм', drift=0.10, Lc=1000.0),
    dict(name='дрейф 10 %, Lc = 3 мм', drift=0.10, Lc=3000.0),
    dict(name='1 % + 0.5 мкм + наклон ±1 нм', amp=0.01, pos=0.5, tilt=1.0),
    dict(name='1 % + 0.5 мкм + наклон ±2 нм', amp=0.01, pos=0.5, tilt=2.0),
    dict(name='10 % + 2 мкм + наклон ±2 нм', amp=0.10, pos=2.0, tilt=2.0),
]


def sample(shots, F, sc, x, region):
    z, w, t = mm.apply_writing_errors(shots, amp_error=sc.get('amp', 0.0), pos_error=sc.get('pos', 0.0),
                                      drift=sc.get('drift', 0.0), drift_length=sc.get('Lc', 1000.0), rng=rng)
    E = mm.written_erv(x, z, w)
    if sc.get('tilt'):
        E = E + mm.fiber_tilt(x, rng.uniform(-sc['tilt'], sc['tilt']))
    an = mm.analyse_modes(mm.make_SNAP(x, E, R_0=62.5, n=1.444), region, F, TOL, N_WORK)
    if not an['confined']:
        return False, np.nan, np.nan
    return an['ok'], an['max_dev'], np.mean(an['FSR_MHz'][:N_WORK]) / (F / 1e6) - 1


grids = {F: mm.make_grid(L=CASES[F][1], dx=5.0) for F in FSRS}
regions = {F: (-CASES[F][0] / 2 - 100, CASES[F][0] / 2 + 100) for F in FSRS}
plans = {F: mm.make_plan(grids[F], F, CASES[F][0], PEDESTAL, kind='A', stage_step=0.1)[0] for F in FSRS}
out = []
t0 = time.time()
for sc in SCENARIOS:
    row = dict(sc)
    for F in FSRS:
        res = [sample(plans[F], F, sc, grids[F], regions[F]) for _ in range(N_SAMPLES)]
        ok = np.array([r[0] for r in res])
        md = np.array([r[1] for r in res])
        mean_dev = np.array([r[2] for r in res])
        row['%d' % (F / 1e6)] = dict(
            P_ok=float(ok.mean()),
            max_dev_median=float(np.nanmedian(md)) if np.any(np.isfinite(md)) else None,
            max_dev_p90=float(np.nanpercentile(md, 90)) if np.any(np.isfinite(md)) else None,
            mean_FSR_dev_std=float(np.nanstd(mean_dev)) if np.any(np.isfinite(mean_dev)) else None,
            not_confined=float(np.mean(~np.isfinite(md))))
    out.append(row)
    print('%-48s' % sc['name'], '  '.join('%2d МГц: P=%.2f med=%4.1f%% p90=%5.1f%%' % (
        F / 1e6, row['%d' % (F / 1e6)]['P_ok'], 100 * (row['%d' % (F / 1e6)]['max_dev_median'] or np.nan),
        100 * (row['%d' % (F / 1e6)]['max_dev_p90'] or np.nan)) for F in FSRS), ' [%.0f s]' % (time.time() - t0))

with open(os.path.join(HERE, 'results_montecarlo.json'), 'w', encoding='utf-8') as fh:
    json.dump(dict(params=dict(cases={'%d' % (F / 1e6): dict(l_mm=CASES[F][0] / 1e3, sample_mm=CASES[F][1] / 1e3) for F in FSRS}, pedestal=PEDESTAL, n_work=N_WORK, tol=TOL, n_samples=N_SAMPLES,
                               plan='A, stage 0.1 um'), scenarios=out), fh, ensure_ascii=False, indent=1)

fig, ax = plt.subplots(figsize=(11, 6))
names = [r['name'] for r in out]
yy = np.arange(len(names))
for j, F in enumerate(FSRS):
    ax.barh(yy + (j - 1) * 0.27, [r['%d' % (F / 1e6)]['P_ok'] for r in out], height=0.27, label='%d МГц' % (F / 1e6))
ax.set_yticks(yy)
ax.set_yticklabels(names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('доля реализаций с FSR_q в пределах ±10 % (q = 0..9)')
ax.set_xlim(0, 1)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'figures', 'montecarlo.png'), dpi=120)
