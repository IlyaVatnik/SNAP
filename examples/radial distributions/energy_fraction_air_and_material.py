# -*- coding: utf-8 -*-
"""
Energy fractions of a whispering-gallery mode in air and in the cylinder material.

A solid fused-silica (SiO2) cylinder of radius R = 125 um supports whispering-gallery
modes (WGM).  For each radial number p = 1 and p = 5 and for both polarizations
(TE and TM) the azimuthal number m is chosen so that the resonance wavelength is as
close as possible to 1.5 um.  Then the radial field distribution is computed and the
fraction of the mode *energy* stored in air (outside the cylinder, r > R) and in the
material (inside the cylinder, r < R) is calculated.

Field model (the same Hankel/Bessel representation as E_capillary in
Field_distribution_for_capillary.py, reduced to a solid cylinder, i.e. R1 = 0):

    psi(r) = J_m(n1 k0 r)          for r <= R
    psi(r) = D * H1_m(n2 k0 r)     for r > R,   D = J_m(n1 k0 R) / H1_m(n2 k0 R)

where psi = E_z for TE polarization and H_z for TM polarization, n1 is the refractive
index of the cylinder material (SiO2), n2 = 1 is the refractive index of air and
H1_m = J_m + i Y_m is the Hankel function of the first kind.

Energy fraction is obtained from the time-averaged electromagnetic energy density
u = (1/4) [ eps0 n(r)^2 |E|^2 + mu0 |H|^2 ], which contains *all* field components
(the radial and azimuthal components enter through the derivatives of psi):

    TE (E = E_z):    u ~ n^2 |psi|^2 + m^2 |psi|^2/(k0^2 r^2) + |dpsi/dr|^2/k0^2
    TM (H = H_z):    u ~ |psi|^2 + m^2 |psi|^2/(k0^2 n^2 r^2) + |dpsi/dr|^2/(k0^2 n^2)

with n(r) = n1 inside the cylinder and n(r) = n2 in air.  The common prefactors
(eps0/4 or mu0/4) cancel when the fraction is computed, and the energy in an annular
region is u(r) * 2*pi*r dr, so the fraction is

    f_region = Integral u(r) r dr  /  Integral u(r) r dr   (over the whole space).
"""

import os
import sys

import numpy as np
from scipy import special

# Make the SNAP package importable (the script lives in SNAP/examples/radial distributions/).
SNAP_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SNAP_DIR)

from Numerical_resonances_wavelengths_capillary_and_cylinder import resonance_cylinder

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
R = 125.0            # cylinder radius, um
n_mat = 1.444        # refractive index of fused silica (SiO2) at 1.5 um
n_air = 1.0          # refractive index of air
lambda_target = 1.5  # target wavelength, um
RADIAL_NUMBERS = [1, 5]
POLARIZATIONS = ['TE', 'TM']

J = special.jv
Y = special.yv
Jp = special.jvp
Yp = special.yvp
H1 = lambda a, b: J(a, b) + 1j * Y(a, b)
H1p = lambda a, b: Jp(a, b) + 1j * Yp(a, b)


def field_cylinder(r, R, n1, n2, k0, m):
    """Return (psi(r), dpsi/dr) of a solid-cylinder WGM (see the module docstring)."""
    D = J(m, n1 * k0 * R) / H1(m, n2 * k0 * R)
    inside = r <= R
    psi = np.where(inside, J(m, n1 * k0 * r), D * H1(m, n2 * k0 * r))
    dpsi = np.where(inside, n1 * k0 * Jp(m, n1 * k0 * r), D * n2 * k0 * H1p(m, n2 * k0 * r))
    return psi, dpsi


def find_azimuthal_number(R, n1, n2, p, pol, lambda_target):
    """Find (resonance_wavelength, m, k0) of the mode with radial number p that is
    closest to lambda_target.

    The azimuthal number is estimated from m ~ 2*pi*n1*R/lambda and then refined by a
    local scan around the estimate.
    """
    m_est = int(round(2 * np.pi * n1 * R / lambda_target))
    wl_est, _ = resonance_cylinder(R, n1, n2, m_est, p, pol=pol, dispersion=False)
    m_ref = int(round(m_est * wl_est / lambda_target))
    best = None
    for m in range(m_ref - 3, m_ref + 4):
        wl, k0 = resonance_cylinder(R, n1, n2, m, p, pol=pol, dispersion=False)
        if best is None or abs(wl - lambda_target) < abs(best[0] - lambda_target):
            best = (wl, m, k0)
    return best


def energy_fractions(R, n1, n2, k0, m, pol, dr=0.0005):
    """Return (fraction_in_material, fraction_in_air) of the WGM energy.

    The full electromagnetic energy density (all field components) is integrated
    over the cylinder cross-section with the 2*pi*r dr area element.
    """
    r = np.arange(dr, R + 40.0, dr)
    psi, dpsi = field_cylinder(r, R, n1, n2, k0, m)
    n_r = np.where(r <= R, n1, n2)
    I = np.abs(psi) ** 2
    dI = np.abs(dpsi) ** 2
    if pol == 'TE':
        u = n_r ** 2 * I + m ** 2 * I / (k0 ** 2 * r ** 2) + dI / k0 ** 2
    elif pol == 'TM':
        u = I + m ** 2 * I / (k0 ** 2 * n_r ** 2 * r ** 2) + dI / (k0 ** 2 * n_r ** 2)
    else:
        raise ValueError('polarization must be "TE" or "TM"')
    total = np.trapezoid(u * r, r)
    inside = r <= R
    frac_mat = np.trapezoid(u[inside] * r[inside], r[inside]) / total
    frac_air = np.trapezoid(u[~inside] * r[~inside], r[~inside]) / total
    return frac_mat, frac_air


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = []
    for pol in POLARIZATIONS:
        for p in RADIAL_NUMBERS:
            wl, m, k0 = find_azimuthal_number(R, n_mat, n_air, p, pol, lambda_target)
            frac_mat, frac_air = energy_fractions(R, n_mat, n_air, k0, m, pol)
            results.append((pol, p, m, wl, frac_mat, frac_air))

    # ----- text output -------------------------------------------------
    header = ('{:<3} {:>3} {:>6} {:>12} {:>14} {:>14}'.format(
        'pol', 'p', 'm', 'wl, um', 'material', 'air'))
    print(header)
    print('-' * len(header))
    for pol, p, m, wl, frac_mat, frac_air in results:
        print('{:<3} {:>3} {:>6} {:>12.5f} {:>13.4f}% {:>13.4f}%'.format(
            pol, p, m, wl, frac_mat * 100, frac_air * 100))

    out_txt = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'energy_fraction_results.txt')
    with open(out_txt, 'w') as f:
        f.write('Energy fractions of a WGM in a solid SiO2 cylinder\n')
        f.write('R = {:.1f} um, target wavelength = {:.2f} um\n\n'.format(R, lambda_target))
        f.write(header + '\n')
        f.write('-' * len(header) + '\n')
        for pol, p, m, wl, frac_mat, frac_air in results:
            f.write('{:<3} {:>3} {:>6} {:>12.5f} {:>13.4f}% {:>13.4f}%\n'.format(
                pol, p, m, wl, frac_mat * 100, frac_air * 100))
    print('\nResults saved to', out_txt)

    # ----- radial distribution plots -----------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    dr = 0.0005
    r = np.arange(dr, R + 6.0, dr)
    for ax, (pol, p, m, wl, frac_mat, frac_air) in zip(axes.ravel(), results):
        wl0, k0 = resonance_cylinder(R, n_mat, n_air, m, p, pol=pol, dispersion=False)
        psi, _ = field_cylinder(r, R, n_mat, n_air, k0, m)
        I = np.abs(psi) ** 2
        I = I / I.max()
        ax.plot(r, I)
        ax.axvline(R, color='r', linestyle=':')
        ax.axvspan(0, R, color='orange', alpha=0.15, label='material (SiO2)')
        ax.axvspan(R, r[-1], color='skyblue', alpha=0.2, label='air')
        ax.set_title('{}  p = {}  (m = {}, $\\lambda$ = {:.4f} um)'.format(
            pol, p, m, wl))
        ax.set_ylabel('normalized intensity')
        ax.text(0.98, 0.80, 'material: {:.3f}%\nair: {:.3f}%'.format(
            frac_mat * 100, frac_air * 100),
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    axes[1, 0].set_xlabel('radius, um')
    axes[1, 1].set_xlabel('radius, um')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)
    fig.suptitle('Radial distribution of WGM energy in a solid SiO2 cylinder, R = 125 um')
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'radial_distribution.png')
    fig.savefig(out_png, dpi=150)
    print('Figure saved to', out_png)
