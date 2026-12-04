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
from shot_model import (SHOT_SIGMA, dose_from_erv, target_erv, required_depth, FIRST_SHOT_ERV)

SHOT_PERIOD_S = 1.1  # s per shot (100 ms on + ~1 s cooling, as in several_shots_introduce_ERV.py); assumption


def shot_density(x, erv_target, model='dose'):
    if model == 'dose':
        D = dose_from_erv(erv_target)
    else:  # plan for the additive (linear) model
        D = erv_target / FIRST_SHOT_ERV
    return D / (np.sqrt(2 * np.pi) * SHOT_SIGMA)


def plan_A(x, rho, stage_step=1.0):
    dx = x[1] - x[0]
    Q = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * dx)])
    n = int(np.floor(Q[-1]))
    z = np.interp(np.arange(n) + 0.5, Q, x)
    return np.round(z / stage_step) * stage_step


def plan_B(x, rho, d=20.0):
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


def make_plan(x, FSR_Hz, l, pedestal, kind='A', model='dose', d=20.0, stage_step=1.0):
    depth = required_depth(FSR_Hz, l)
    T = target_erv(x, depth, l, pedestal)
    rho = shot_density(x, T, model)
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
