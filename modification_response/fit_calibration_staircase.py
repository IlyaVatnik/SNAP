# -*- coding: utf-8 -*-
"""
R_s and rho_0 of the saturation curve from the spectrogram of a written staircase (CO2_modification.md, 3.1).

ERV(rho) = R_s*(1 - exp(-rho/rho_0)), rho - shots per mm of fiber summed over all passes, rho_0 (1/mm) - the density
at which the ERV reaches 63 % of R_s. For ShotResponse the levels are saved with the dose N = rho*sqrt(2*pi)*sigma
("shots into one point"), so N_0 = rho_0*sqrt(2*pi)*sigma with sigma of SHOT_FWHM.

Steps:
1. resonance families - the strongest dips of the spectrum (or FAMILIES);
2. cutoff of every family along the scan - the longest wavelength where the detrended signal dips;
3. the staircase is located on the median ERV trace (or Z_START/DIRECTION), its levels taken in the middle of
   every step relative to the background outside it;
4. fit of R_s, rho_0 to the median over families, and to each family separately (their spread shows how much
   the result depends on the family).

All settings are in the block below. Run as a script or cell by cell (Spyder).
"""
import os
import re
import sys
import numpy as np
import matplotlib.pyplot as plt

try:
    from SNAP import modification_model as mm
except ImportError:  # running from a plain checkout of the repository
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
    import modification_model as mm

# =============================================================================
# SETTINGS
# =============================================================================
SPECTROGRAM = r'Calibration_after_annealing_0_5_mms_5__10_times_focus_was_at__-34_mm.SNAP'
PLAN_IMS = r'calibration_staircase_110-220-440-900_L0.25mm_25passes_P19.5.ims'  # densities and step length
                         # are read from its comment line; None - use DENSITIES and STEP_LENGTH below
DENSITIES = [110, 220, 440, 900]   # shots per mm of every step, lowest first (used if PLAN_IMS is None)
STEP_LENGTH = 0.25       # mm

FAMILIES = None          # nm, wavelengths of the resonance families to use; None - the N_FAMILIES strongest
N_FAMILIES = 5
WL_RANGE = None          # (min, max) nm to look for families in; None - whole spectrum
WINDOW = (-0.03, 0.16)   # nm around every family where its cutoff is looked for; must cover the largest shift

Z_START = None           # mm, start of the first (lowest) step on the spectrogram axis; None - automatic
DIRECTION = None         # +1: steps go towards larger z, -1: towards smaller; None - automatic
TRIM = 0.06              # mm cut at both ends of every step

N_REF, R_0 = 1.444, 62.5e-3   # refractive index and fiber radius (mm), as in modification_model

OUT_CSV = None           # e.g. '2026-12-22_staircase_annealed_P19.5.csv' -> ShotResponse file next to this script
CONDITIONS = []          # lines for the csv header: fiber, pre-annealing, power (ImpulseMaker), open time and period,
                         # number of passes, focusing; e.g. ['pre-annealing 7 % at 0.5 mm/s', 'power 19.5, 100 ms, 5 s']
SHOW_PLOT = True
# =============================================================================


def read_plan_comment(fname):
    '''Step densities (shots/mm) and step length (mm) from the comment of make_calibration_plan.py.'''
    with open(fname, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    m = re.search(r'steps \(shots/mm\):\s*([\d.,\s]+);\s*step length\s*([\d.]+)\s*mm', text)
    if not m:
        raise ValueError('no "steps (shots/mm): ...; step length ... mm" line in ' + fname)
    return [float(v) for v in m.group(1).replace(' ', '').strip(',').split(',')], float(m.group(2))


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    if PLAN_IMS:
        densities, step_length = read_plan_comment(PLAN_IMS if os.path.isabs(PLAN_IMS) else os.path.join(here, PLAN_IMS))
    else:
        densities, step_length = list(DENSITIES), STEP_LENGTH
    sp = mm.load_spectrogram(SPECTROGRAM if os.path.isabs(SPECTROGRAM) else os.path.join(here, SPECTROGRAM))
    wl, z, S = sp['wavelengths'], sp['z'], sp['signal']
    print('spectrogram {}: {} positions {:.3f}...{:.3f} mm (axis {}), {:.2f}...{:.2f} nm'.format(
        sp['date'], len(z), z[0], z[-1], sp['axis_key'], wl[0], wl[-1]))

    families = np.asarray(FAMILIES) if FAMILIES is not None else mm.find_mode_families(wl, S, N_FAMILIES, wl_range=WL_RANGE)
    print('families, nm:', np.round(families, 3))
    traces = mm.cutoff_traces(wl, S, families, window=WINDOW)
    st = mm.staircase_levels(z, traces, densities, step_length, z_start=Z_START, direction=DIRECTION, trim=TRIM,
                             families=families, n=N_REF, R_0=R_0)
    print('staircase: {:.3f} -> {:.3f} mm'.format(st['z_start'], st['z_end']))

    print('\n{:>8} {:>10} {:>10} {:>9}'.format('shots/mm', 'ERV, nm', 'spread', 'dose N'))
    for r, e, s_, D in zip(densities, st['erv_nm'], st['spread_nm'], mm.density_to_dose(densities)):
        print('{:>8.0f} {:>10.2f} {:>10.2f} {:>9.1f}'.format(r, e, s_, D))

    fit = mm.fit_saturation_density(densities, st['erv_nm'])
    sig = mm.fwhm_to_sigma(mm.SHOT_FWHM)
    print('\nmedian over families: R_s = {:.2f} +- {:.2f} nm, rho_0 = {:.0f} +- {:.0f} /mm, '
          'N_0 = {:.1f} (SHOT_FWHM {} mm), residuals {} nm'.format(
              fit['R_s'], fit['R_s_err'], fit['rho_0'], fit['rho_0_err'],
              fit['rho_0'] * np.sqrt(2 * np.pi) * sig, mm.SHOT_FWHM, np.round(fit['residuals'], 2)))
    print('per family:')
    for f, lv in zip(families, st['levels_nm']):
        try:
            ff = mm.fit_saturation_density(densities, lv)
            print('  {:.3f} nm: R_s = {:.2f} nm, rho_0 = {:.0f} /mm'.format(f, ff['R_s'], ff['rho_0']))
        except RuntimeError:
            print('  {:.3f} nm: fit failed'.format(f))

    if OUT_CSV:
        fname = mm.save_staircase_response(os.path.join(here, OUT_CSV), densities, st['erv_nm'], header_lines=[
            'spectrogram: ' + os.path.basename(SPECTROGRAM), 'step densities (shots/mm): ' + ', '.join(
                '{:g}'.format(r) for r in densities) + '; step length {:g} mm'.format(step_length),
            'ERV = median over families ' + ', '.join('{:.3f}'.format(f) for f in families) + ' nm',
            'fit: R_s = {:.2f} nm, rho_0 = {:.0f} /mm'.format(fit['R_s'], fit['rho_0'])] + list(CONDITIONS))
        print('ShotResponse file:', fname, '->', mm.ShotResponse(fname))

    if SHOW_PLOT:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.6, 1]))
        a1.plot(z, st['shift_nm'], '.', ms=2)
        edges = st['z_start'] + st['direction'] * step_length * np.arange(len(densities) + 1)
        for i, e in enumerate(st['erv_nm']):
            a1.hlines(e, *sorted(edges[i:i + 2]), color='k')
        a1.axhline(0, color='grey', lw=0.6)
        a1.set_xlabel('{}, mm'.format(sp['axis_key'])), a1.set_ylabel('ERV, nm (median over families)')
        rr = np.linspace(0, max(densities) * 1.1, 200)
        a2.errorbar(densities, st['erv_nm'], yerr=st['spread_nm'], fmt='o', capsize=2)
        a2.plot(rr, fit['R_s'] * (1 - np.exp(-rr / fit['rho_0'])), 'k')
        a2.axhline(fit['R_s'], color='grey', ls='--', lw=0.6)
        a2.set_xlabel('shots per mm (all passes)'), a2.set_ylabel('ERV, nm')
        a2.set_title('R_s = {:.2f} nm, rho_0 = {:.0f} /mm'.format(fit['R_s'], fit['rho_0']))
        fig.tight_layout()
        plt.show()
