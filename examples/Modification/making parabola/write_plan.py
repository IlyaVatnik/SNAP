# -*- coding: utf-8 -*-
"""
Inverse problem: shot plan {z_i} that writes the target ERV (pedestal + parabola).

Target dose D_t(z) = F^-1(ERV_target(z)) (baseline 'dose' model, see shot_model.py).
Sum of Gaussians ≈ (shot density) * sqrt(2π)σ, so shot density ρ(z) = D_t(z)/(sqrt(2π)σ).

Two plans:
  'A' - one shot per position, variable spacing (positions = where the cumulative ρ crosses i+1/2),
        rounded to the stage step;
  'B' - fixed grid with spacing d, integer number of shots per position (error diffusion).
"""
import numpy as np
from shot_model import (SHOT_FWHM, fwhm_to_sigma, dose_from_erv, target_erv, required_depth, FIRST_SHOT_ERV,
                        writing_order)

SHOT_PERIOD_S = 1.1  # s per shot (100 ms on + ~1 s cooling, as in several_shots_introduce_ERV.py); assumption


def shot_density(x, erv_target, model='dose', fwhm=SHOT_FWHM):
    """
    Shot density ρ(z), shots per μm, needed to write erv_target (nm) on the grid x (μm).
    model='dose'     - the dose D(z) is converted to ERV through the saturation curve (shot_model.py);
    model='additive' - every shot adds FIRST_SHOT_ERV·Gaussian, no saturation.
    """
    if model == 'dose':
        D = dose_from_erv(erv_target)
    else:  # plan for the additive (linear) model
        D = erv_target / FIRST_SHOT_ERV
    return D / (np.sqrt(2 * np.pi) * fwhm_to_sigma(fwhm))


def plan_A(x, rho, stage_step=0.1):
    """
    Plan A: one shot per position, variable spacing.
    Shot i is placed where the cumulative number of shots ∫ρ dz equals i + 1/2,
    then the position is rounded to the positioning step stage_step (μm).
    Returns an array of shot positions z_i (μm), one entry per shot.
    """
    dx = x[1] - x[0]
    Q = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * dx)])
    n = int(np.floor(Q[-1]))
    z = np.interp(np.arange(n) + 0.5, Q, x)
    return np.round(z / stage_step) * stage_step


def plan_B(x, rho, d=20.0):
    """
    Plan B: fixed grid of positions with spacing d (μm), integer number of shots per position.
    The rounding error is carried over to the next position (error diffusion).
    Returns (shot positions with repeats, unique positions, number of shots at each position).
    """
    grid = np.arange(x[0], x[-1] + d / 2, d)
    want = np.interp(grid, x, rho) * d
    counts = np.zeros(len(grid), dtype=int)
    err = 0.0
    for i, w in enumerate(want):
        c = int(np.round(w + err))
        c = max(c, 0)
        err += w - c
        counts[i] = c
    return np.repeat(grid, counts), grid[counts > 0], counts[counts > 0]


def make_plan(x, FSR_Hz, l, pedestal, kind='A', model='dose', d=20.0, stage_step=0.1, fwhm=SHOT_FWHM):
    """
    Shot plan for a target 'pedestal + parabola' with a given axial FSR.

    Parameters
    ----------
    x : array, μm
        Uniform grid along the fiber (e.g. shot_model.make_grid(L=10000, dx=5)).
        It must cover the whole parabola (|z| ≤ l/2); the parabola is centred at z = 0.
    FSR_Hz : float, Hz
        Target axial FSR, e.g. 30e6. Together with l it defines the depth δr (shot_model.required_depth),
        δr ∝ l²·FSR². The written peak, pedestal + δr, must stay below the saturation R_s ≈ 10.6 nm.
    l : float, μm
        Full width of the parabola (ERV of the parabola part is 0 at z = ±l/2).
        Wider parabola at the same FSR -> deeper, more modes in the parabola, more shots,
        more tolerant to the fiber tilt (see report.md, 4.1).
    pedestal : float, nm
        Uniform level C under the parabola. Shape (and FSR) does not depend on it; it keeps the edges
        writable: without it the shots near the parabola edges are spaced by > FWHM and the edges get bumpy.
        ~0.3 nm is enough (spacing ≲ FWHM); more only adds shots and noise. Baseline: 0.3 nm.
    kind : 'A' or 'B'
        'A' - one shot per position, variable spacing, rounded to stage_step (baseline);
        'B' - fixed grid with spacing d, several shots per position.
    model : 'dose' or 'additive'
        Writing model used to compute the plan (see shot_model.written_erv).
    d : float, μm
        Grid spacing for kind='B' only. 20 μm is too coarse (FSR errors 10–24 %), ≤ 5 μm recommended.
    stage_step : float, μm
        Positioning step for kind='A' only: shot positions are rounded to it.
        0.1 μm -> FSR_q errors ≲ 0.3 %; 1 μm -> up to ~6 % (report.md, section 3).
    fwhm : float, μm
        Width (FWHM) of a single-shot Gaussian modification used for planning.

    Returns
    -------
    shots : array, μm
        Positions of all shots in writing order (left to right), one entry per shot.
    T : array, nm
        Target ERV on the grid x (what has to be written, without the fiber tilt).
    info : dict
        Summary: depth_nm, n_shots, n_positions, max_shots_per_position, min/max spacing (μm),
        time_h (at SHOT_PERIOD_S per shot).

    Example
    -------
    >>> x = make_grid(L=12000, dx=5)
    >>> shots, T, info = make_plan(x, 30e6, l=10000, pedestal=0.3, kind='A', stage_step=0.1)
    >>> np.savetxt('plan_30MHz.txt', shots, fmt='%.1f', header='shot positions, um')
    """
    depth = required_depth(FSR_Hz, l)
    T = target_erv(x, depth, l, pedestal)
    rho = shot_density(x, T, model, fwhm)
    if kind == 'A':
        shots = plan_A(x, rho, stage_step)
        positions, counts = np.unique(shots, return_counts=True)
    else:
        shots, positions, counts = plan_B(x, rho, d)
    info = dict(FSR_MHz=FSR_Hz / 1e6, l_mm=l / 1e3, depth_nm=depth, pedestal_nm=pedestal,
                kind=kind, n_shots=len(shots), n_positions=len(positions),
                max_shots_per_position=int(counts.max()),
                min_spacing_um=float(np.min(np.diff(positions))) if len(positions) > 1 else np.nan,
                max_spacing_um=float(np.max(np.diff(positions))) if len(positions) > 1 else np.nan,
                time_h=len(shots) * SHOT_PERIOD_S / 3600)
    return shots, T, info


def save_plan_csv(fname, shots, n_passes=1, z_origin_mm=0.0, shot_period=SHOT_PERIOD_S, approach_um=100.0,
                  header_info=None):
    """
    Save the shot plan for writing, ready for the stage program: one row per stage step, in the order of execution.

    shots       - shot positions from make_plan (μm, relative to the parabola centre, sorted left to right);
    n_passes    - number of interleaved passes (see shot_model.writing_order);
    z_origin_mm - stage coordinate of the parabola centre, mm (stage position = z_origin_mm + z/1000);
    approach_um - before every pass (including the first one) the stage moves to approach_um to the LEFT of the
                  first shot of the pass without firing, so that every position is approached from the same side;
    header_info - dict of parameters written to the header as comments ('#').
    Columns:
      step              - row number (order of execution), from 1;
      fire              - 1: move to the position and fire one shot; 0: only move (approach), no shot;
      pass              - pass number, from 1;
      shot              - shot number, from 1 (0 for approach rows);
      stage_position_mm - absolute stage coordinate, mm;
      z_um              - position relative to the parabola centre, μm;
      time_s            - nominal time of the step at shot_period per shot (approach rows: time of the next shot).
    """
    shots = np.asarray(shots, dtype=float)
    pass_id, t_rank = writing_order(len(shots), n_passes)
    order = np.argsort(t_rank)
    z = shots[order]
    p = pass_id[order] + 1
    rows = []
    n_shot = 0
    for i in range(len(z)):
        if i == 0 or p[i] != p[i - 1]:
            za = z[i] - approach_um
            rows.append((0, p[i], 0, z_origin_mm + za / 1000, za, n_shot * shot_period))
        n_shot += 1
        rows.append((1, p[i], n_shot, z_origin_mm + z[i] / 1000, z[i], (n_shot - 1) * shot_period))
    rows = np.array(rows)
    rows = np.column_stack([np.arange(1, len(rows) + 1), rows])
    lines = ['# CO2 shot plan for a parabolic SNAP resonator (examples/Modification/making parabola)']
    for k, v in (header_info or {}).items():
        lines.append('# {} = {}'.format(k, v))
    lines.append('# n_shots = {}, n_passes = {}, z_origin_mm = {}, shot_period_s = {}, approach_um = {}'.format(
        len(z), n_passes, z_origin_mm, shot_period, approach_um))
    lines.append('# fire=1: move and shoot; fire=0: approach move without shot (every pass goes left to right)')
    lines.append('step,fire,pass,shot,stage_position_mm,z_um,time_s')
    with open(fname, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
        np.savetxt(fh, rows, delimiter=',', fmt=['%d', '%d', '%d', '%d', '%.5f', '%.2f', '%.1f'])
    return fname


def save_plan_ims(fname, shots, laser_power, open_time_ms=100, period_ms=1000, n_passes=1, z_origin_mm=0.0,
                  approach_um=100.0, comment_lines=None):
    """
    Save the same plan as save_plan_csv in the ImpulseMaker savefile format (*.ims), mode 'Point by point'.

    ImpulseMaker executes the table row by row: moves the stage to the coordinate (mm) and fires N shots
    (N = 0 -> only move). Here every row is either one shot (N = 1) or an approach move (N = 0) before a pass,
    in the order of writing (interleaved passes, every pass left to right).
    NB: 'Slice by slice' must NOT be used with this file: it re-sorts the rows and alternates the direction.

    laser_power  - value of the power box of ImpulseMaker (as in its calibration files, %), must be set explicitly;
    open_time_ms - shutter open time, ms (100 ms for the calibration curve in shot_response.csv);
    period_ms    - shutter period per shot, ms (open + close); the stage move time comes on top of it.
    File layout (ImpulseMaker.fileClicked / saveConfig):
      n_rows / power open period / processing type / anneal power, speed / n_rows lines "x<TAB>N" /
      start end step of the function generator / number of code lines / code lines.
    """
    shots = np.asarray(shots, dtype=float)
    pass_id, t_rank = writing_order(len(shots), n_passes)
    order = np.argsort(t_rank)
    z = shots[order]
    p = pass_id[order]
    rows = []
    for i in range(len(z)):
        if i == 0 or p[i] != p[i - 1]:
            rows.append((z_origin_mm + (z[i] - approach_um) / 1000, 0))
        rows.append((z_origin_mm + z[i] / 1000, 1))
    code = ['# CO2 shot plan for a parabolic SNAP resonator,',
            '# generated by examples/Modification/making parabola (SNAP).',
            '# {} shots, {} passes, approach {} um; rows with N=0 are approach moves.'.format(
                len(z), n_passes, approach_um)]
    code += ['# ' + c for c in (comment_lines or [])]
    code += ['f = 0']
    xs = [r[0] for r in rows]
    with open(fname, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('{}\n'.format(len(rows)))
        fh.write('{} {} {}\n'.format(float(laser_power), int(open_time_ms), int(period_ms)))
        fh.write('Point by point\n')
        fh.write('0.0 0.0')
        for x, n in rows:
            fh.write('\n{:.5f}\t{}'.format(x, n))
        fh.write('\n')
        fh.write('{:.5f} {:.5f} {}\n'.format(min(xs), max(xs), 0.01))
        fh.write('{}\n'.format(len(code)))
        fh.write('\n'.join(code))
    return fname
