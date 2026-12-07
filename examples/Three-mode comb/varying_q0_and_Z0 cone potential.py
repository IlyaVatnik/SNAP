# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 19:25:42 2025

@author: Илья
"""

from SNAP import SNAP_MI_threshold
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time


Z0_array=np.arange(0,0.2,0.0025) # mm


h_width=3 # mm
MaxERV=14.4 # nm (former radius variation 0.01 mkm times n=1.444)
z_ERV=np.linspace(-h_width*0.7, h_width*0.7,num=1000) # mm
ERV=np.zeros(len(z_ERV))
ERV[np.abs(z_ERV) <= h_width/2] = MaxERV
length_of_steepness=0.2 # mm
mask1 = (z_ERV > h_width/2) & (z_ERV <= h_width/2 + length_of_steepness)
ERV[mask1] = np.linspace(MaxERV, 0, np.sum(mask1))
mask2= (z_ERV <- h_width/2) & (z_ERV>= -h_width/2 - length_of_steepness)
ERV[mask2] = np.linspace(0, MaxERV, np.sum(mask2))
cone=1.44 # nm/mm
ERV+=cone*(z_ERV-np.min(z_ERV))
ERV+=np.random.random(len(z_ERV))*0.72 # nm


params = {
# 'delta_0': 4e6, #total losses s^-1
# 'delta_c': 2e6, # taper coupling, s^-1
'Gamma': 3e6, # internal losses of the resonator, s^-1
'Z_taper': 0, #   Taper position along z, mm
'q0': 0, # Pump axial mode number (counting from 0)
'mu_max': 4, # maximum detuning that is taken into account
'P_max': 1, # Desired power threshold
'm_val': 354, # azimuthal number
'CouplingWidth': 1e-3, #  half-width of the taper in the constriction (half-width of the Gaussian function), mm
'RadiusFiber':62.5e-3, # Fiber radius, mm
'z_ERV': z_ERV,  # grid for ERV in mm. Note that internal interpolation will be applied!
'ERV': ERV,         # ERV, in nm
'C2':25000*1e3, # mm/s
'ImD':25000*1e3 # mm/s
}

file='results test.data'

plt.figure()
plt.plot(z_ERV,ERV)

SNAP = SNAP_MI_threshold.SNAP_nonlinear_system(params,dim_space=2**12)
SNAP.calculate_modes()
SNAP.calculate_pump_mode_params()
C2=SNAP.C2
ImD=SNAP.ImD
q0_array=np.arange(15,SNAP.axial_number_of_modes)
thresholds_array=np.ones((len(q0_array),len(Z0_array)))*np.nan
mu_array=np.ones((len(q0_array),len(Z0_array)))*np.nan
#%%
k=0
time_tic_1=time.time()
N_steps=len(q0_array)*len(Z0_array)
for ii,q0 in enumerate(q0_array):
    SNAP.q0=q0
    for jj,Z0 in enumerate(Z0_array):
        
        
        SNAP.Z_taper=Z0
        SNAP.delta_0=None
        min_threshold,mu,_ = SNAP.find_min_positive_threshold()
        thresholds_array[ii,jj]=min_threshold
        mu_array[ii,jj]=mu
        k+=1
        time_tic_2=time.time()
        time_elapsed=(time_tic_2-time_tic_1)
        time_remaining=(N_steps-k+1)*time_elapsed/k
        print(f'Scanning at q0={q0} Z0={Z0}, step {k} of {N_steps}, time elapsed for step {time_elapsed/k:.1f} s, time remaining={time_remaining//60:.0f} min {np.mod(time_remaining,60):.1f} s')

    with open(file,'wb') as f:
        pickle.dump([params,q0_array,Z0_array,thresholds_array,mu_array],f)    
    
#%%


