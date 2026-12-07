# -*- coding: utf-8 -*-
"""
Example of SNAP.modification_model: inspect the mode structure of a parabola written by the CO2 laser
on a fiber with its own linear ERV growth, and export the shot plan (csv and ImpulseMaker *.ims).

ERV = (written by the shot plan, with random writing errors) + fiber tilt.
ERV convention: delta_lambda/lambda_0 = ERV/(R_0*n), ERV in nm, x in mkm.

All settings are in the block below. Run cell by cell (Spyder) or as a script.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

try:
    from SNAP import modification_model as mm
except ImportError:  # running from a plain checkout of the repository
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
    import modification_model as mm
C_LIGHT = mm.LIGHT_SPEED

# =============================================================================
# SETTINGS
# =============================================================================
# --- target -------------------------------------------------------------------
FSR_target = 61e6        # Hz, target axial FSR
l = 8000                 # mkm, full width of the parabola (depth follows from FSR and l: δr ∝ l²·FSR²)
pedestal = 0.3           # nm, uniform level under the parabola (keeps the edges smooth)
FSR_tolerance = 0.10     # relative, for counting modes "in range"
# examples: 30 MHz tilt-tolerant -> FSR_target=30e6, l=10000, L_sample=12000

# --- fiber and shot response ------------------------------------------------------
LAMBDA_0 = 1550.0        # nm
R_0 = 62.5               # mkm, fiber radius
N_REF = 1.444            # refractive index
response_file = mm.DEFAULT_RESPONSE_FILE  # calibration dReff(N): csv in SNAP/modification_response or ImpulseMaker *.mjen

# --- sample -------------------------------------------------------------------
L_sample = 10000         # mkm, sample length (computational grid); must be > l
dx = 5                   # mkm, grid step (≤ FWHM/5; N = L_sample/dx points, the dense solver is ~N^3)
tilt = 2.0               # nm per 10 mm, fiber's own linear ERV growth (zero at the sample centre)

# --- shot plan ----------------------------------------------------------------
plan_kind = 'A'          # 'A': one shot per position, variable spacing, positions rounded to stage_step
                         # 'B': fixed grid with spacing grid_step, integer number of shots per position
stage_step = 0.1         # mkm, plan A: positions are rounded to this step (stage resolution)
grid_step = 5.0          # mkm, plan B: spacing of the positions
shot_FWHM_plan = 50.0    # mkm, single-shot Gaussian FWHM assumed when computing the plan

# --- export of the plan for writing --------------------------------------------
save_plan = True         # write the plan to a csv file (ideal positions: no errors, no fiber tilt)
z_origin_mm = 0.0        # mm, stage coordinate of the parabola centre (stage position = z_origin_mm + z)
approach_um = 100.0      # mkm, before every pass the stage moves this far LEFT of the first shot (row with fire=0)
plan_folder = 'plans'    # subfolder next to this script
# ImpulseMaker file (*.ims, mode 'Point by point') with the same plan:
laser_power = 19         # value of the ImpulseMaker power box, %. 19 % = 6.81 W in the power log
                         # modification_response/laser_power_2021-06-13 (calibration: 6.8 W). None -> no .ims
open_time_ms = 100       # ms, shutter open time (100 ms in the calibration)
period_ms = 1000         # ms, shutter period per shot (open + close), as in ImpulseMaker
stage_move_s = 0.1       # s, stage move + overhead between shots (comes on top of period_ms)

# --- what really happens when writing ----------------------------------------
shot_FWHM_real = 50.0    # mkm, real single-shot FWHM (set ≠ shot_FWHM_plan to see a width mismatch)
amp_error = 0.0          # relative std of a single shot dose, independent shot to shot (0.01 = 1 %)
pos_error = 0.0          # mkm, std of a single shot position (stage accuracy), independent
drift = 0.0              # relative std of a slow dose drift along z, not tied to time
drift_length = 1000.0    # mkm, correlation length of that drift
seed = 1                 # random seed (None -> new realisation every run)

# --- laser power drift in time and writing in several passes -------------------
power_drift = mm.LASER_POWER_STD            # relative std of the laser power: 0.005 measured at 6.8 W; 0 -> off
power_corr_time = mm.LASER_POWER_CORR_TIME  # s, correlation time of the power fluctuations: ~60 s measured
power_sensitivity = 35.0 # d ln(dose)/d ln(power): 1 % of power -> ~power_sensitivity % of dose.
                         # 35 from SNAP_ThermalModel (100 ms shot, N_0~39, peak ~1394 C); realistic range 25-40,
                         # to be checked experimentally (see apply_writing_errors in modification_model.py)
shot_period = period_ms / 1000 + stage_move_s  # s per shot: ImpulseMaker waits period_ms per shot (open time
                                                # included), then moves the stage
n_passes = 16            # the plan is written in n interleaved passes, each = whole parabola with 1/n of the dose
pass_pos_error = 5.0     # mkm, std of a rigid shift of each pass (re-positioning of the sample between passes)
pass_amp_error = 0.0     # relative std of the dose of each pass (e.g. transverse re-alignment in the beam)

# --- systematic stage error (lead screw), the same in every pass -----------------
stage_periodic_amp = 0.0       # mkm, amplitude of the periodic position error (0 -> off)
stage_periodic_period = 1000.0 # mkm, its period (lead screw pitch ~0.5-2 mm; full step ~pitch/200)

# --- spectrogram ----------------------------------------------------------------
res_width = 0.02e-3      # nm, HWHM of resonances (inner losses); must be < FSR in wavelength
points_per_FSR = 5       # wavelength points per FSR
spectrogram_scale = 'log'
# =============================================================================

#%% plan and written ERV
response = mm.ShotResponse(response_file)
print(response)
x = mm.make_grid(L=L_sample, dx=dx)
shots, ERV_target, info = mm.make_plan(x, FSR_target, l, pedestal, kind=plan_kind,
                                       d=grid_step, stage_step=stage_step, fwhm=shot_FWHM_plan, response=response,
                                       n=N_REF, R_0=R_0, shot_period=shot_period)
# The plan depends only on the target (FSR, l, pedestal, plan settings), NOT on the fiber tilt or errors:
# tilt and errors below are used only to simulate what the written resonator will look like.
if save_plan:
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), plan_folder)
    os.makedirs(folder, exist_ok=True)
    fname = os.path.join(folder, 'plan_{:.0f}MHz_l{:.1f}mm_C{:.2f}nm_{}{}_{}passes.csv'.format(
        FSR_target / 1e6, l / 1e3, pedestal, plan_kind,
        '_step{:g}um'.format(stage_step) if plan_kind == 'A' else '_grid{:g}um'.format(grid_step), n_passes))
    mm.save_plan_csv(fname, shots, n_passes=n_passes, z_origin_mm=z_origin_mm, shot_period=shot_period,
                  approach_um=approach_um,
                  header_info=dict(FSR_target_MHz=FSR_target / 1e6, l_um=l, pedestal_nm=pedestal,
                                   depth_nm=round(info['depth_nm'], 4), plan_kind=plan_kind,
                                   stage_step_um=stage_step, grid_step_um=grid_step,
                                   shot_FWHM_um=shot_FWHM_plan, n_shots=info['n_shots'],
                                   shot_response=repr(response)))
    print('plan saved to', fname)
    if laser_power is None:
        print('laser_power is not set -> .ims file for ImpulseMaker is NOT written')
    else:
        fname_ims = mm.save_plan_ims(fname[:-4] + '.ims', shots, laser_power, open_time_ms, period_ms,
                                  n_passes=n_passes, z_origin_mm=z_origin_mm, approach_um=approach_um,
                                  comment_lines=['FSR {:.0f} MHz, l = {:.0f} um, pedestal {} nm, plan {}'.format(
                                      FSR_target / 1e6, l, pedestal, plan_kind)])
        print('ImpulseMaker plan saved to', fname_ims)

rng = np.random.default_rng(seed)
z_real, weights, t_shots = mm.apply_writing_errors(
    shots, amp_error=amp_error, pos_error=pos_error, drift=drift, drift_length=drift_length,
    power_drift=power_drift, power_corr_time=power_corr_time, power_sensitivity=power_sensitivity,
    shot_period=shot_period, n_passes=n_passes, pass_pos_error=pass_pos_error, pass_amp_error=pass_amp_error,
    stage_periodic_amp=stage_periodic_amp, stage_periodic_period=stage_periodic_period, rng=rng)
ERV_written = mm.written_erv(x, z_real, weights, fwhm=shot_FWHM_real, response=response)
ERV = ERV_written + mm.fiber_tilt(x, tilt)

FSR_lambda = LAMBDA_0 ** 2 * FSR_target / (C_LIGHT * 1e9)               # nm, FSR in wavelength
dERV_FSR = N_REF * R_0 * 1e3 * FSR_lambda / LAMBDA_0                    # nm of ERV per FSR
print('plan {}: depth={:.3f} nm, shots={}, positions={}, max shots/position={}, spacing {:.1f}..{:.1f} mkm, '
      'time={:.2f} h in {} passes ({:.1f} min per pass)'.format(
          plan_kind, info['depth_nm'], info['n_shots'], info['n_positions'],
          info['max_shots_per_position'], info['min_spacing_um'], info['max_spacing_um'],
          info['n_shots'] * shot_period / 3600, n_passes, info['n_shots'] * shot_period / 60 / n_passes))
print('FSR = {:.3f} pm in wavelength = {:.1f} pm of ERV'.format(FSR_lambda * 1e3, dERV_FSR * 1e3))

fig = plt.figure(101)  # numbers 2,3 are used by SNAP.plot_ERV and plot_spectrum
plt.clf()
plt.plot(x, ERV_target, '--', label='target (written part)')
plt.plot(x, ERV_written, label='written')
plt.plot(x, mm.fiber_tilt(x, tilt), ':', label='fiber tilt {} nm/10 mm'.format(tilt))
plt.plot(x, ERV, 'k', label='total ERV')
plt.xlabel(r'Position, $\mu$m')
plt.ylabel('ERV, nm')
plt.legend()
plt.tight_layout()

fig = plt.figure(102)
plt.clf()
inside = np.abs(x) < l / 2
plt.plot(x[inside], (ERV_written - ERV_target)[inside] * 1e3)
plt.axhspan(-dERV_FSR * 1e3, dERV_FSR * 1e3, color='orange', alpha=0.15, label='±1 FSR in ERV units')
plt.xlabel(r'Position, $\mu$m')
plt.ylabel('written − target, pm')
plt.title('writing error')
plt.legend()
plt.tight_layout()

fig = plt.figure(107)
plt.clf()
ax = fig.subplots(2, 1)
ax[0].scatter(t_shots / 60, weights, c=np.arange(len(shots)) % n_passes, s=3, cmap='viridis')
ax[0].set_xlabel('time, min')
ax[0].set_ylabel('dose factor of a shot')
ax[0].set_title('dose factor of every shot (colour = pass)')
ax[1].scatter(shots, weights, c=np.arange(len(shots)) % n_passes, s=3, cmap='viridis')
ax[1].set_xlabel(r'Position, $\mu$m')
ax[1].set_ylabel('dose factor of a shot')
plt.tight_layout()

#%% number of shots vs coordinate
bin_width = 50  # mkm
bins = np.arange(-L_sample / 2, L_sample / 2 + bin_width, bin_width)
counts, edges = np.histogram(shots, bins=bins)
fig = plt.figure(103)
plt.clf()
ax = fig.subplots()
ax.bar(edges[:-1], counts, width=bin_width, align='edge', alpha=0.7)
ax.set_xlabel(r'Position, $\mu$m')
ax.set_ylabel('Shots per {:.0f} '.format(bin_width) + r'$\mu$m')
ax.set_title('Plan {}: {} shots'.format(plan_kind, info['n_shots']))
ax2 = ax.twinx()
ax2.plot(np.sort(shots), np.arange(1, len(shots) + 1), 'k', lw=1)
ax2.set_ylabel('Cumulative number of shots')
ax.set_xlim(-l / 2 - 300, l / 2 + 300)
plt.tight_layout()

#%% modes and FSR (all bound modes)
ERV_max = ERV.max()
wave_min = LAMBDA_0 - 3 * FSR_lambda                                      # just below ERV = 0
wave_max = LAMBDA_0 * (1 + (ERV_max + 3 * dERV_FSR) * 1e-3 / R_0 / N_REF)  # above the top
lambda_array = np.arange(wave_min, wave_max, FSR_lambda / points_per_FSR)

model = mm.make_SNAP(x, ERV, lambda_array, lambda_0=LAMBDA_0, R_0=R_0, n=N_REF, res_width=res_width)
model.set_taper_params(absS=np.sqrt(0.8), phaseS=0.0, ReD=0.00, ImD_exc=0e-3, Csquared=0.00001)
model.find_modes()
model.calculate_mode_lengths()
analysis = mm.analyse_modes(model, (-l / 2 - 100, l / 2 + 100), FSR_target, FSR_tolerance)
FSR = analysis['FSR_MHz']          # MHz, FSR_q = nu_(q+1) - nu_q (SNAP.get_FSR), q = 0 is the deepest mode
N_ok = analysis['n_in_tolerance']
centre_q0 = np.sum(x * model.mode_distribs[0] ** 2) / np.sum(model.mode_distribs[0] ** 2)
print('bound modes: {}; consecutive modes from q=0 with FSR within ±{:.0f} %: {}'.format(
    model.mode_number, FSR_tolerance * 100, N_ok))
print('FSR_q, MHz (q=0..9):', np.round(FSR[:10], 2))
print('centre of q=0 mode: {:.0f} mkm, length L_0={:.0f} mkm'.format(centre_q0, model.mode_lengths[0]))

fig = plt.figure(104)
plt.clf()
plt.plot(np.arange(len(FSR)), FSR, '.-')
plt.axhspan(FSR_target / 1e6 * (1 - FSR_tolerance), FSR_target / 1e6 * (1 + FSR_tolerance),
            color='g', alpha=0.15, label='±{:.0f} %'.format(FSR_tolerance * 100))
if N_ok:
    plt.axvline(N_ok - 1, color='g', ls='--', label='{} modes in range'.format(N_ok))
plt.ylim(0, FSR_target / 1e6 * 2)
plt.xlabel('q')
plt.ylabel('FSR_q, MHz')
plt.legend()
plt.tight_layout()

fig = plt.figure(105)
plt.clf()
ERV_levels = (model.mode_wavelengths - LAMBDA_0) / LAMBDA_0 * R_0 * N_REF * 1e3
plt.plot(x, ERV, 'k')
step = max(1, model.mode_number // 30)  # draw at most ~30 modes
for q in range(0, model.mode_number, step):
    p = model.mode_distribs[q] ** 2
    m = p > 0.01
    plt.plot(x[m], ERV_levels[q] + 0.9 * step * dERV_FSR * p[m], lw=0.8)
plt.xlabel(r'Position, $\mu$m')
plt.ylabel('ERV, nm')
plt.title('modes q = 0, {}, {}, ... (|Z|$^2$)'.format(step, 2 * step))
plt.tight_layout()

#%% spectrogram over all bound modes
print('spectrogram: {} wavelengths x {} positions, {} modes'.format(len(lambda_array), len(x), model.mode_number))
model.plot_spectrogram(scale=spectrogram_scale, ERV_axis=True, plot_ERV=True)
plt.xlim(-l / 2 - 300, l / 2 + 300)

#%% spectrum at the centre of the q=0 mode
model.plot_spectrum(centre_q0, scale='log')
plt.show()
