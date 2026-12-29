# -*- coding: utf-8 -*-
"""
Shot plan for the saturation calibration ("staircase", CO2_modification.md, section 3.1) -> ImpulseMaker *.ims.

Several steps of uniform shot density, written one after another along the fiber, all by the same interleaved
passes as a working plan. After writing, the ERV of every step is read from the spectrogram (cutoff in the middle
of the step minus background) and fitted with ERV = R_s*(1 - exp(-rho/rho_0)), rho - shots per mm.

The calibration must be written in the same conditions as the working plans: same fiber after the same
pre-annealing, same laser power, open time and period, same focusing procedure.
Put it 2-3 mm away from the working area and from the place where the focus was set.

All settings are in the block below. Run as a script or cell by cell (Spyder).
"""
import os
import sys
import numpy as np

try:
    from SNAP import modification_model as mm
except ImportError:  # running from a plain checkout of the repository
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
    import modification_model as mm

# =============================================================================
# SETTINGS
# =============================================================================
# --- staircase ---------------------------------------------------------------
STEP_DENSITIES = [110, 220, 440,650, 900,1200, 1500]  # shots per mm (sum over all passes), in the order of writing along x.
                                       # Chosen from the record of 2026-12-09 (power 19.5, period 5 s): the last
                                       # step should reach >~0.9 of saturation. For another power scale them.
DENSITY_SCALE = 1.0      # common factor for STEP_DENSITIES
STEP_LENGTH = 0.3       # mm, length of every step (plateau must be >~0.25 mm to read its ERV from the cutoff)
N_PASSES = 25            # interleaved passes, as in the working plan
STAGE_STEP = 1e-4        # mm, positions are rounded to the stage step

# --- position on the sample ----------------------------------------------------
Z_START_MM = 70.0        # mm, stage coordinate of the beginning of the first (lowest) step. CHECK before writing:
                         # 2-3 mm away from the working area and from the focus-setting shots
APPROACH_MM = 0.1        # mm, approach move before every pass (no shot)

# --- laser (ImpulseMaker) --------------------------------------------------------
LASER_POWER = 19.5       # value of the ImpulseMaker power box, as in the working plan
OPEN_TIME_MS = 100       # ms, shutter open time
PERIOD_MS = 5000         # ms, period per shot; must be the same as in the working plan (it enters the dose)

# --- pre-annealing (box "Fiber annealing" of ImpulseMaker, V. 2.7 or later) --------
# Only fills the fields: the annealing is started by its own Start button, before the staircase.
ANNEAL_POWER = 7.0       # value of the anneal power box; None - do not write annealing (fiber without it)
ANNEAL_SPEED = 0.5       # mm/s
ANNEAL_REPEATS = 1       # number of passes
ANNEAL_START_MM = None   # mm, stage coordinates of the annealed part, 0.1 mm precision. None - the staircase
ANNEAL_STOP_MM = None    # with ANNEAL_MARGIN_MM on each side. CHECK: the laser must not reach the fiber holders
ANNEAL_MARGIN_MM = 2.0   # mm

# --- output --------------------------------------------------------------------
OUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calibration_plans')
SAVE_CSV = True          # also save the plan as csv (one row per step, for the record)
# =============================================================================


def staircase_shots(densities, step_length, stage_step=STAGE_STEP, dx=1e-4):
    '''
    Shot positions (mm, from 0, sorted) for consecutive steps of uniform density (shots per mm).
    Returns (shots, step edges in mm, number of shots in every step).
    '''
    densities = np.asarray(densities, dtype=float)
    edges = np.arange(len(densities) + 1) * step_length
    x = np.arange(0, edges[-1] + dx / 2, dx)
    idx = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(densities) - 1)
    rho = densities[idx]
    shots = mm.plan_A(x, rho, stage_step)
    counts = np.histogram(shots, bins=edges)[0]
    return shots, edges, counts


def anneal_settings(z_first, z_last):
    '''
    Anneal parameters for save_plan_ims from the settings above (None if ANNEAL_POWER is None).
    z_first, z_last - ends of the staircase, stage coordinates in mm; they must be inside the annealed part.
    '''
    if ANNEAL_POWER is None:
        return None
    # rounded outwards to 0.1 mm, the precision of the ImpulseMaker fields
    start = np.floor(round((z_first - ANNEAL_MARGIN_MM) * 10, 6)) / 10 if ANNEAL_START_MM is None else ANNEAL_START_MM
    stop = np.ceil(round((z_last + ANNEAL_MARGIN_MM) * 10, 6)) / 10 if ANNEAL_STOP_MM is None else ANNEAL_STOP_MM
    if min(start, stop) > z_first + 1e-9 or max(start, stop) < z_last - 1e-9:
        raise ValueError('annealed part {:g}...{:g} mm does not cover the staircase {:g}...{:g} mm'.format(
            start, stop, z_first, z_last))
    return dict(power=ANNEAL_POWER, speed=ANNEAL_SPEED, start=float(start), stop=float(stop), repeats=ANNEAL_REPEATS)


if __name__ == '__main__':
    densities = np.asarray(STEP_DENSITIES, dtype=float) * DENSITY_SCALE
    shots, edges, counts = staircase_shots(densities, STEP_LENGTH)
    period_s = PERIOD_MS / 1000
    anneal = anneal_settings(Z_START_MM + edges[0], Z_START_MM + edges[-1])
    if anneal is None:
        anneal_text = 'none'
    else:
        anneal_text = 'power {power:g}, {speed:g} mm/s, {start:g}...{stop:g} mm, {repeats} pass(es)'.format(**anneal)

    print('Staircase calibration plan')
    print('{:>5} {:>13} {:>13} {:>8}'.format('step', 'stage x, mm', 'shots/mm', 'shots'))
    for i, (rho, c) in enumerate(zip(densities, counts)):
        print('{:>5} {:>6.3f}-{:<6.3f} {:>13.0f} {:>8d}'.format(
            i + 1, Z_START_MM + edges[i], Z_START_MM + edges[i + 1], rho, c))
    print('total {} shots, {} passes, ~{:.0f} min at {:g} s per shot'.format(
        len(shots), N_PASSES, len(shots) * period_s / 60, period_s))
    print('pre-annealing:', anneal_text)

    os.makedirs(OUT_FOLDER, exist_ok=True)
    name = 'calibration_staircase_{}_L{:g}mm_{}passes_P{:g}'.format(
        '-'.join('{:.0f}'.format(r) for r in densities), STEP_LENGTH, N_PASSES, LASER_POWER)
    # plans with different annealing must not overwrite each other
    name += '_noanneal' if anneal is None else '_anneal{power:g}_{speed:g}mms_x{repeats}'.format(**anneal)
    steps_line = 'steps (shots/mm): ' + ', '.join('{:.0f}'.format(r) for r in densities) + \
                 '; step length {:g} mm; x from {:g} mm'.format(STEP_LENGTH, Z_START_MM)
    fname_ims = mm.save_plan_ims(os.path.join(OUT_FOLDER, name + '.ims'), shots, LASER_POWER, OPEN_TIME_MS,
                                 PERIOD_MS, n_passes=N_PASSES, z_origin_mm=Z_START_MM, approach_mm=APPROACH_MM,
                                 comment_lines=['saturation calibration, staircase (CO2_modification.md, 3.1)',
                                                steps_line, 'pre-annealing: ' + anneal_text],
                                 anneal=anneal)
    print('ImpulseMaker plan saved to', fname_ims)
    if SAVE_CSV:
        fname_csv = mm.save_plan_csv(os.path.join(OUT_FOLDER, name + '.csv'), shots, n_passes=N_PASSES,
                                     z_origin_mm=Z_START_MM, shot_period=period_s, approach_mm=APPROACH_MM,
                                     header_info=dict(plan='saturation calibration, staircase',
                                                      step_densities_per_mm=list(densities),
                                                      step_length_mm=STEP_LENGTH,
                                                      step_edges_stage_mm=list(np.round(Z_START_MM + edges, 4)),
                                                      laser_power=LASER_POWER, open_time_ms=OPEN_TIME_MS,
                                                      period_ms=PERIOD_MS, pre_annealing=anneal_text))
        print('csv saved to', fname_csv)
