# -*- coding: utf-8 -*-
"""
Glow of the fiber when the CO2 laser is focused into one point (22 %, one 100 ms shot, beam not moving),
and its change when the power differs by 1 % from the set value (22 % -> 21.78 / 22.22 %).

T(x,t) is calculated by SNAP_ThermalModel, then the brightness is
    S(t) = integral dx integral dlambda  B(lambda, T(x,t)) * D(lambda),
B - Planck function, D - response of the detector:
    eye              - photopic curve V(lambda), energy units;
    camera + IR cut  - 0.4-0.7 um, photons, flat response;
    camera, no filter - 0.4-1.0 um, photons, flat response (a real silicon sensor falls towards 1 um).
Silica is nearly transparent here and its emissivity is unknown, so only RELATIVE brightness has a meaning
(the emissivity is assumed not to change within the ~20 K produced by 1 % of the power).

Power in the model: see POWER_FACTOR below and CO2_modification.md, sections 2, 3 and 8.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from SNAP import SNAP_ThermalModel as TM

# --- shot --------------------------------------------------------------------------
POWER_PERCENT = 22                    # value set on the laser controller, %
POWER_CHANGES = [-0.01, 0, 0.01]      # relative to the set power; must contain 0
T_ON = 0.1                            # s, shutter open time
T_TOTAL = 0.3                         # s, calculated time (shot + cooling)
R_OUT = 0.0625                        # mm

# --- laser --------------------------------------------------------------------------
W_PER_PERCENT = 0.36                  # W on the laser per 1 % (power log: 8 % - 2.87 W, 19 % - 6.81 W)
POWER_FACTOR = 6.25 / 6.8             # power in the model / power on the laser, from the calibration shots
DEFOCUSING = 0                        # mm
ABSORBED_FRACTION = 0.76              # E along the fiber axis

T_STEP = 0.001                        # s, output step
DT = 0.5e-3                           # s, step of the thermal solver

lam = np.linspace(0.38, 1.0, 311)     # um
DETECTORS = {                         # response per unit of energy; photon counting gives the factor lambda
    'eye': 1.019 * np.exp(-285.4 * (lam - 0.559)**2),
    'camera + IR cut': lam * ((lam >= 0.4) & (lam <= 0.7)),
    'camera, no filter': lam * (lam >= 0.4),
}


def heat(P):
    '''one shot with the power P (W on the laser); returns x (mm), times (s), T (C) [time, x]'''
    x, x_ERV, ERV_0 = TM.make_graded_grids(-15, 15, [0, 0], [0, 0], 0.002, max_step=0.2, growth=1.05)
    w_y, w_z, _, _ = TM.CO2_laser_spot_after_cylindrical_lens(400, defocusing_shift=DEFOCUSING)
    model = TM.SNAP_ThermalModel(x, np.full(len(x), 20.0), T_bound=20, r_out=R_OUT, absorption=0,
                                 medium_name='fused_silica')
    n, n_on = int(round(T_TOTAL / T_STEP)) + 1, int(round(T_ON / T_STEP))
    times = np.arange(n) * T_STEP
    powers = np.where(np.arange(n) < n_on, P * POWER_FACTOR, 0)
    model.set_external_CO2_laser_parameters(times, powers, np.zeros(n), w_y, 0, w_z,
                                            absorbed_fraction=ABSORBED_FRACTION)
    model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=0, lambda_0=1550)
    model.set_taper_parameters(0, 0, 0, 0)
    model.solve_full_system(dt=DT, log=False)
    return x, times, model.T_dynamics.astype(float)


# brightness of a point as a function of temperature, tabulated: C2/(lambda*T), C2 = 14388 um*K
T_table = np.arange(0., 3001.)
planck = lam**-5 / np.expm1(14387.77 / (lam * (T_table[:, None] + 273.15)))
BRIGHTNESS = {name: trapezoid(planck * D, lam, axis=1) for name, D in DETECTORS.items()}


def glow(T, detector):
    '''brightness of every point (arb. units); interpolation of the logarithm: it changes by orders of magnitude'''
    return np.exp(np.interp(T, T_table, np.log(BRIGHTNESS[detector])))


def fwhm(x, y):
    i = np.nonzero(y >= y.max() / 2)[0]
    a, b, h = i[0], i[-1], y.max() / 2
    return np.interp(-h, [-y[b], -y[b + 1]], [x[b], x[b + 1]]) - np.interp(h, [y[a - 1], y[a]], [x[a - 1], x[a]])


if __name__ == '__main__':
    P_0 = POWER_PERCENT * W_PER_PERCENT
    results = {d: heat(P_0 * (1 + d)) for d in POWER_CHANGES}
    x, times, T_ref = results[0]
    k_end = int(round(T_ON / T_STEP))          # end of the shot: the hottest and the brightest moment

    print('Set power {:g} % = {:.2f} W on the laser, shot {:g} ms'.format(POWER_PERCENT, P_0, T_ON * 1e3))
    print('Relative brightness: at the end of the shot / integrated over the whole flash\n')
    print('{:>8}{:>10}'.format('power', 'T_max, C') + ''.join('{:>22}'.format(name) for name in DETECTORS))
    for d, (_, _, T) in results.items():
        line = '{:>+7.1f}%{:>10.1f}'.format(100 * d, T.max())
        for name in DETECTORS:
            S = trapezoid(glow(T, name), x, axis=1)
            S_0 = trapezoid(glow(T_ref, name), x, axis=1)
            line += '{:>13.3f} / {:.3f} '.format(S[k_end] / S_0[k_end], S.sum() / S_0.sum())
        print(line)
    print('\nFWHM of the glowing spot: ' + ', '.join(
        '{} {:.0f} um'.format(name, 1e3 * fwhm(x, glow(T_ref[k_end], name))) for name in DETECTORS))

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False})
    det = 'camera + IR cut'
    norm_x = glow(T_ref[k_end], det).max()
    norm_t = trapezoid(glow(T_ref[k_end], det), x)
    fig, axes = plt.subplots(ncols=3, figsize=(11, 3.8), layout='constrained')
    colors = plt.cm.plasma(np.linspace(0.05, 0.75, len(results)))
    for (d, (_, _, T)), color, style in zip(results.items(), colors, ['--', '-', '-.', ':'] * 3):
        label = '{:+g} %'.format(100 * d) if d else 'set power'
        axes[0].plot(times * 1e3, T.max(axis=1), style, color=color, label=label)
        axes[1].plot(times * 1e3, trapezoid(glow(T, det), x, axis=1) / norm_t, style, color=color)
        axes[2].plot(x * 1e3, glow(T[k_end], det) / norm_x, style, color=color)
    axes[0].set(xlabel='Time, ms', ylabel='Peak temperature, °C')
    axes[0].set_title('1 % of power is hardly visible in T...', loc='left')
    axes[0].legend()
    axes[1].set(xlabel='Time, ms', ylabel='Brightness of the spot ({})'.format(det), xlim=(0, 200))
    axes[1].set_title('...but clearly in the glow', loc='left')
    axes[2].set(xlabel='Coordinate along the fiber, µm', ylabel='Brightness, rel. units', xlim=(-250, 250))
    axes[2].set_title('Glowing spot at the end of the shot', loc='left')
    plt.show()
