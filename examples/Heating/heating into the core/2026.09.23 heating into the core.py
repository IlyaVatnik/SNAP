

from SNAP import SNAP_ThermalModel
import numpy as np
import matplotlib.pyplot as plt
import os

L=200 ## mm, fiber sample length

r_out=0.0625
r_in=0.0

t_max=60
t_step=1

core_position=-100 # mm, position where the controlling light enters the core (splice)
core_end_position=80 # mm, end of the active (doped) core section
absorption_db_per_m=80 # dB/m
ESA_parameter=0.15
splice_transmission=0.7



thermal_x_step=0.05
mode_resolution_x=thermal_x_step

x_ERV_init=np.arange(-0.5,0.5,mode_resolution_x)
ERV_0_init=x_ERV_init*0

'''
make noneven x grid
'''
x,x_ERV,ERV_0=SNAP_ThermalModel.make_uneven_grids(-L, L, x_ERV_init,ERV_0_init,mode_resolution_x,thermal_x_step)

if not os.path.exists('data'):
    os.makedirs('data')
#%%

T_0=np.ones(len(x))*20
model=SNAP_ThermalModel.SNAP_ThermalModel(x,T_0,T_bound=T_0[0],r_out=r_out, r_in=r_in, absorption=0,medium_name='fused_silica', boundary_left='neumann', boundary_right='neumann')

times=np.arange(0,t_max,t_step)

for P_0 in [0.01,0.04]:
    print(P_0)
    powers=P_0*np.ones(len(times))
    model.set_core_heating_parameters(times, powers, core_position, core_end_position, absorption_db_per_m, ESA_parameter=ESA_parameter, splice_transmission=splice_transmission)

    model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=0, lambda_0=1550)
    model.set_taper_parameters( taper_C2=0, taper_ImD=0,taper_position=0, taper_losses=0)

    model.solve_full_system(dt=0.5e-3)
    model.save_model('data\\Power={} W.model'.format(P_0))

# model.plot_T_dynamics()
#%%

plt.figure()
for P_0 in [0.01,0.04]:
    model=SNAP_ThermalModel.load_model('data\\Power={} W.model'.format(P_0))
    plt.plot(model.x, model.T_dynamics[-1], label='{} W'.format(P_0))
plt.xlabel('Coordinate, mm')
plt.ylabel('Temperature, C')
plt.legend()
plt.tight_layout()
plt.show()
