# -*- coding: utf-8 -*-
"""
How the width of the CO2 modification depends on the laser power.

One 100 ms shot (focus on the fiber, setup as in CO2_modification.md, section 8) for several powers;
shots are assumed independent (long pauses), so after N shots ERV(x) = R_max*(1 - q(x)**N),
q(x) = 1 - ERV_1(x)/R_max. Prints peak temperature, N0, FWHM of the single-shot dose -ln q(x)
and FWHM of the ERV after 10, 30 and 60 shots, and at equal ERV of 5 nm in the centre.
Results are in CO2_modification.md, section 5.
"""
import numpy as np
from SNAP import SNAP_ThermalModel as TM

R_MAX = 10.59            # nm, saturation from the calibration
P_0 = 6.25               # W, power in the model matching the calibration (N0 = 40); 6.8 W on the laser
POWER_FACTORS = [0.90, 0.95, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.05, 1.10]
SHOTS = [10, 30, 60]
ERV_EQUAL = 5.0          # nm, ERV in the centre for the equal-amplitude comparison


def one_shot(P):
    x, x_ERV, ERV_0 = TM.make_graded_grids(-30, 30, np.array([-0.3, 0.3]), np.array([0., 0.]), 0.001,
                                           max_step=0.2, growth=1.05)
    w_y, w_z, _, _ = TM.CO2_laser_spot_after_cylindrical_lens(400, defocusing_shift=0)
    model = TM.SNAP_ThermalModel(x, np.full(len(x), 20.0), T_bound=20, r_out=0.0625, absorption=0,
                                 medium_name='fused_silica')
    dt_out = 0.002
    n, n_on = int(round(3.0 / dt_out)), int(round(0.1 / dt_out))
    times = np.arange(n) * dt_out
    powers = np.where(np.arange(n) < n_on, P, 0.)
    model.set_external_CO2_laser_parameters(times, powers, np.zeros(n), w_y, 0, w_z, absorbed_fraction=0.76)
    model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=0, lambda_0=1550)
    model.set_taper_parameters(0, 0, 0, 0)
    model.solve_full_system(dt=0.5e-3, log=False)
    ERV_1, _ = model.estimate_ERV_through_relaxation()
    return model.x_ERV, np.asarray(ERV_1, dtype=float), float(np.max(model.T_dynamics))


def fwhm(x, y):
    h = y.max() / 2
    i = np.where(y >= h)[0]
    a, b = i[0], i[-1]
    return np.interp(h, [y[b + 1], y[b]], [x[b + 1], x[b]]) - np.interp(h, [y[a - 1], y[a]], [x[a - 1], x[a]])


if __name__ == '__main__':
    print('P/P0   T_max,C   N0     FWHM dose,um  ' + '  '.join('N=%d: ERV nm / FWHM um' % N for N in SHOTS)
          + '   ERV=%g nm: N / FWHM um' % ERV_EQUAL)
    for f in POWER_FACTORS:
        x, ERV_1, T_max = one_shot(P_0 * f)
        q = 1 - ERV_1 / R_MAX
        dose = -np.log(np.clip(q, 1e-300, 1))
        line = '%.3f  %7.0f  %6.1f  %8.1f       ' % (f, T_max, 1 / dose.max(), fwhm(x, dose) * 1e3)
        for N in SHOTS:
            ERV = R_MAX * (1 - q ** N)
            line += '   %5.2f / %5.1f         ' % (ERV.max(), fwhm(x, ERV) * 1e3)
        N_eq = np.log(1 - ERV_EQUAL / R_MAX) / np.log(q.min())
        line += '   %6.1f / %5.1f' % (N_eq, fwhm(x, R_MAX * (1 - q ** N_eq)) * 1e3)
        print(line, flush=True)
