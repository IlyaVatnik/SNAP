# -*- coding: utf-8 -*-
"""
Temperature of the fiber during the pre-annealing: CW CO2 laser at 7 %, focused, scanned at 0.5 mm/s.

The beam runs from X_START to X_END; after ~1-2 s the temperature profile is quasi-stationary and simply moves
with the beam. Prints peak temperature, length of the hot zone, time above T_annealing, cooling rate and the
fraction of the frozen-in stress relaxed in one pass; plots T along the fiber and T(t) at x=0.

Power in the model: percents -> W on the laser (power log) -> x POWER_FACTOR. The factor covers everything that
is not known (optics losses, absorbed fraction) and is found from the reference point of CO2_modification.md:
one 100 ms shot at 6.8 W heats the fiber to 1393 C.

The result depends strongly on the surface losses: the scan is quasi-stationary, so (unlike for 100 ms shots)
nearly all the heat leaves through the surface. Hence several variants of LOSSES; for each of them POWER_FACTOR is
found again, so all the variants agree with the same reference shot.
"""
import numpy as np
import matplotlib.pyplot as plt
from SNAP import SNAP_ThermalModel as TM

# --- annealing -------------------------------------------------------------------
POWER_PERCENT = 7        # value set on the laser controller, %
V_BEAM = 0.5             # mm/s
X_START, X_END = -3, 3   # mm, scanned region
R_OUT = 0.0625           # mm
L = 30                   # mm, half-length of the fiber

# --- laser ------------------------------------------------------------------------
W_PER_PERCENT = 0.36     # W on the laser per 1 % (power log: 8 % - 2.87 W, 19 % - 6.81 W)
LENS_DISTANCE = 400      # mm, laser - cylindrical lens (f=22 mm)
DEFOCUSING = 0           # mm
ABSORBED_FRACTION = 0.76 # E along the fiber axis (CO2_modification.md, section 2)
P_REF, T_REF = 6.8, 1393 # W on the laser and peak temperature (C) of the reference 100 ms shot

# --- surface losses: name -> (emissivity, heat exchange W/mm^2/K); None - value from media_params -------------
# media_params: emissivity 0.92, h = 10 W/m^2/K. For a 125 um fiber in still air h is expected to be
# ~100-200 W/m^2/K (thin cylinder, Nu<~1), and emissivity at >1000 C may be well below 0.92.
LOSSES = {
    'library: eps=0.92, h=10':  (None, None),
    'eps=0.3, h=10':            (0.3, None),
    'eps=0.92, h=100':          (None, 100e-6),
    'eps=0.3, h=100':           (0.3, 100e-6),
    'eps=0.3, h=200':           (0.3, 200e-6),
}

# --- numerics -----------------------------------------------------------------------
X_STEP = 0.005           # mm, grid in the scanned region (spot radius is 0.039 mm)
T_STEP = 0.01            # s, output step; the beam moves V_BEAM*T_STEP = 5 um per step
DT = 1e-3                # s, step of the thermal solver


def make_model(x_range, x_step, losses):
    emissivity, heat_exchange = losses
    x, x_ERV, ERV_0 = TM.make_graded_grids(-L, L, x_range, [0, 0], x_step, max_step=0.2, growth=1.05)
    model = TM.SNAP_ThermalModel(x, np.full(len(x), 20.0), T_bound=20, r_out=R_OUT, absorption=0,
                                 medium_name='fused_silica', emissivity=emissivity)
    if heat_exchange is not None:
        model.gamma *= heat_exchange / model.medium.heat_exchange
    model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=0, lambda_0=1550)
    model.set_taper_parameters(0, 0, 0, 0)
    return model


def run(model, times, P, positions, dt, defocusing=0):
    w_y, w_z, _, _ = TM.CO2_laser_spot_after_cylindrical_lens(LENS_DISTANCE, defocusing_shift=defocusing)
    model.set_external_CO2_laser_parameters(times, np.full(len(times), P), positions, w_y, 0, w_z,
                                            absorbed_fraction=ABSORBED_FRACTION)
    model.solve_full_system(dt=dt, log=False)
    return model


def find_power_factor(losses):
    '''power in the model / power on the laser, for which the reference shot reaches T_REF'''
    times = np.arange(51) * 0.002  # 100 ms
    shot = lambda P: run(make_model([0, 0], 0.002, losses), times, P, np.zeros(51), 0.5e-3).T_dynamics.max()
    P0, P1 = 5.7, 6.0
    T0, T1 = shot(P0), shot(P1)
    while abs(T1 - T_REF) > 0.5:   # secant method
        P0, P1, T0 = P1, P1 + (T_REF - T1) * (P1 - P0) / (T1 - T0), T1
        T1 = shot(P1)
    return P1 / P_REF


def anneal(losses, factor):
    model = make_model([X_START, X_END], X_STEP, losses)
    times = np.arange(int(round((X_END - X_START) / V_BEAM / T_STEP)) + 1) * T_STEP
    return run(model, times, POWER_PERCENT * W_PER_PERCENT * factor, X_START + V_BEAM * times, DT, DEFOCUSING)


if __name__ == '__main__':
    print('{:g} % = {:.2f} W on the laser, {:g} mm/s'.format(POWER_PERCENT, POWER_PERCENT * W_PER_PERCENT, V_BEAM))
    models, rows = {}, []
    for name, losses in LOSSES.items():
        factor = find_power_factor(losses)
        model = models[name] = anneal(losses, factor)
        i = np.argmin(abs(model.x))            # the point x=0, passed by the beam in the middle of the scan
        T, t = model.T_dynamics[:, i], model.times
        T_ann = model.medium.T_annealing
        hot = model.x[model.T_dynamics[len(t) // 2] > T_ann]
        cooling = -np.gradient(T, t)[T.argmax():][np.argmin(abs(T[T.argmax():] - T_ann))] if T.max() > T_ann else np.nan
        ERV, _ = model.estimate_ERV_through_relaxation()
        rows.append((name, factor, T.max(), np.ptp(hot) if len(hot) else 0, np.sum(T > T_ann) * T_STEP, cooling,
                     100 * ERV[i] / model.get_ERV_max()))

    print('\n{:<26}{:>8}{:>10}{:>14}{:>14}{:>14}{:>12}'.format(
        'losses (h in W/m^2/K)', 'factor', 'T_max, C', 'zone >T_ann', 'time >T_ann', 'cooling K/s', 'relaxed, %'))
    for r in rows:
        print('{:<26}{:>8.3f}{:>10.0f}{:>11.2f} mm{:>12.2f} s{:>14.0f}{:>12.3g}'.format(*r))
    print('T_ann = {:g} C; cooling rate at T_ann; relaxed - fraction of the frozen-in stress, one pass'.format(T_ann))

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False})
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10, 4), layout='constrained')
    model = models[next(iter(models))]
    for t, color in zip([1, 3, 6, 9, 12], plt.cm.viridis(np.linspace(0, 0.85, 5))):
        k = int(round(t / T_STEP))
        ax1.plot(model.x, model.T_dynamics[k], color=color)
        ax1.annotate('{:g} s'.format(t), (model.CO2_positions[k], model.T_dynamics[k].max()), xytext=(0, 4),
                     textcoords='offset points', ha='center', color=color)
    ax1.set_xlim(X_START - 2, X_END + 2)
    ax1.set_xlabel('Coordinate along the fiber, mm')
    ax1.set_ylabel('Temperature, °C')
    ax1.set_title('Hot zone moves with the beam (library losses)', loc='left')

    for (name, model), style in zip(models.items(), ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1))]):
        i = np.argmin(abs(model.x))
        ax2.plot(model.times, model.T_dynamics[:, i], ls=style, label=name)
    for ax in (ax1, ax2):
        ax.axhline(T_ann, color='0.6', lw=0.8, zorder=0)
        ax.set_ylim(0, None)
        ax.margins(y=0.08)
    ax2.text(2.2, T_ann + 12, 'annealing point', color='0.4')
    ax2.set_xlim(2, 12)
    ax2.set_xlabel('Time, s (the beam passes x=0 at {:g} s)'.format(-X_START / V_BEAM))
    ax2.set_ylabel('Temperature at x=0, °C')
    ax2.set_title('Peak temperature depends on the surface losses', loc='left')
    ax2.legend(title='h in W/m²/K')
    plt.show()
