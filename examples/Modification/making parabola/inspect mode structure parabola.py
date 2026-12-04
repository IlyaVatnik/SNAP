# -*- coding: utf-8 -*-
"""
Inspect the mode structure of the parabola written by the CO2 laser (FSR 60 MHz)
on a fiber with its own linear ERV growth (tilt).

ERV = (written by shot plan A, 'dose' model, see shot_model.py / write_plan.py) + fiber tilt.
ERV convention: delta_lambda/lambda_0 = ERV/(R_0*n), ERV in nm, x in mkm.
Run cell by cell (Spyder) or as a script.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers of this example
from shot_model import (SNAP_model, make_grid, written_erv, fiber_tilt, required_depth,
                        LAMBDA_0, R_0, N_REF)
from write_plan import make_plan

# --- choose a case ---------------------------------------------------------
# '60MHz'      : FSR 60 MHz, l = 8 mm on a 10 mm sample
# '30MHz_wide' : FSR 30 MHz, l = 12 mm on a 14 mm sample (wide parabola keeps FSR within
#                ±10 % at fiber tilt up to ±2 nm/10 mm; with l = 8 mm it fails, see report.md, 4.1)
CASE = '60MHz'
CASES = {'60MHz': dict(FSR_target=60e6, l=8000, L_sample=10000),
         '30MHz_wide': dict(FSR_target=30e6, l=12000, L_sample=14000)}

FSR_target = CASES[CASE]['FSR_target']  # Hz
l = CASES[CASE]['l']                    # mkm, parabola width
L_sample = CASES[CASE]['L_sample']      # mkm, sample (grid) length
pedestal = 1.0          # nm
tilt = 2.0              # nm per 10 mm, fiber's own linear ERV growth (zero at sample centre)
stage_step = 0.1        # mkm, positioning step of the shot plan

x = make_grid(L=L_sample, dx=5)   # mkm

shots, ERV_target, info = make_plan(x, FSR_target, l, pedestal, kind='A', stage_step=stage_step)
ERV_written = written_erv(x, shots)
ERV = ERV_written + fiber_tilt(x, tilt)
print('depth={:.3f} nm, shots={}, time={:.2f} h'.format(required_depth(FSR_target, l), info['n_shots'], info['time_h']))

# wavelength window: from ~25 modes below the top of the profile up to slightly above it
top = ERV.max()
dERV_FSR = N_REF * R_0 * 1e3 * FSR_target / (299792458 / (LAMBDA_0 * 1e-9))  # nm of ERV per FSR
ERV_window = (top - 25 * dERV_FSR, top + 3 * dERV_FSR)
wave_min, wave_max = [LAMBDA_0 * (1 + e * 1e-3 / R_0 / N_REF) for e in ERV_window]
res = 0.02e-3  # nm
lambda_array = np.arange(wave_min, wave_max, res)

model = SNAP_model.SNAP(x, ERV, lambda_array, lambda_0=LAMBDA_0, res_width=0.02e-3, R_0=R_0, refractive_index=N_REF)
model.set_taper_params(absS=np.sqrt(0.8), phaseS=0.0, ReD=0.00, ImD_exc=0e-3, Csquared=0.00001)

#%% ERV
fig = plt.figure(101)  # numbers 2,3 are used by SNAP.plot_ERV and plot_spectrum
plt.plot(x, ERV_target, '--', label='target (written part)')
plt.plot(x, ERV_written, label='written')
plt.plot(x, fiber_tilt(x, tilt), ':', label='fiber tilt {} nm/10 mm'.format(tilt))
plt.plot(x, ERV, 'k', label='total ERV')
plt.xlabel(r'Position, $\mu$m')
plt.ylabel('ERV, nm')
plt.legend()
plt.tight_layout()

#%% number of shots vs coordinate
bin_width = 50  # mkm (= shot FWHM)
bins = np.arange(-l / 2 - bin_width, l / 2 + 2 * bin_width, bin_width)
counts, edges = np.histogram(shots, bins=bins)
fig = plt.figure(104)
ax = fig.subplots()
ax.bar(edges[:-1], counts, width=bin_width, align='edge', alpha=0.7)
ax.set_xlabel(r'Position, $\mu$m')
ax.set_ylabel('Shots per {:.0f} '.format(bin_width) + r'$\mu$m')
ax.set_title('Shot plan: {} shots, min spacing {:.1f} '.format(info['n_shots'], info['min_spacing_um']) + r'$\mu$m')
ax2 = ax.twinx()
ax2.plot(np.sort(shots), np.arange(1, len(shots) + 1), 'k', lw=1)
ax2.set_ylabel('Cumulative number of shots')
plt.tight_layout()

#%% modes and FSR
model.find_modes()
model.calculate_mode_lengths()
FSR = model.get_FSR() * 1e3  # MHz (mode_wavelengths go from the deepest mode)
print('number of modes:', model.mode_number)
print('FSR_q, MHz (q=0..9):', np.round(FSR[:10], 2))
centre_q0 = np.sum(x * model.mode_distribs[0] ** 2) / np.sum(model.mode_distribs[0] ** 2)
print('centre of q=0 mode: {:.0f} mkm, length L_0={:.0f} mkm'.format(centre_q0, model.mode_lengths[0]))

fig = plt.figure(102)
plt.plot(np.arange(len(FSR[:30])), FSR[:30], 'o-')
plt.axhspan(FSR_target / 1e6 * 0.9, FSR_target / 1e6 * 1.1, color='g', alpha=0.15, label='±10 %')
plt.xlabel('q')
plt.ylabel('FSR_q, MHz')
plt.legend()
plt.tight_layout()

fig = plt.figure(103)
ERV_levels = (model.mode_wavelengths - LAMBDA_0) / LAMBDA_0 * R_0 * N_REF * 1e3
plt.plot(x, ERV, 'k')
for q in range(10):
    p = model.mode_distribs[q] ** 2
    m = p > 0.01
    plt.plot(x[m], ERV_levels[q] + 0.9 * dERV_FSR * p[m])
plt.ylim(ERV_levels[9] - 4 * dERV_FSR, top + 3 * dERV_FSR)
plt.xlabel(r'Position, $\mu$m')
plt.ylabel('ERV, nm')
plt.title('first 10 modes, |Z|^2')
plt.tight_layout()

#%% spectrogram (takes ~1 min)
model.plot_spectrogram(scale='log', ERV_axis=True, plot_ERV=True)
plt.xlim(-l / 2 - 300, l / 2 + 300)

#%% spectrum at the centre of the q=0 mode
model.plot_spectrum(centre_q0, scale='log')
plt.show()
