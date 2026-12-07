# -*- coding: utf-8 -*-
"""
Created on Wed Jun 18 19:42:14 2025

@author: Илья
"""

from SNAP import SNAP_MI_threshold
import numpy as np
import matplotlib.pyplot as plt
import pickle

q0=45

z0=0.03 # mm

file='results.data'
with open(file,'rb') as f:
    D=pickle.load(f)
params,q0_array,Z0_array,thresholds_array=D[0],D[1],D[2],D[3]
if 'z_dr' in params: # results saved before SNAP_MI_threshold v.3.0: lengths in mkm, radius variation dr in mkm
    Z0_array=Z0_array*1e-3
    z_ERV,ERV=params['z_dr']*1e-3,params['dr']*1e3*1.444
else:
    z_ERV,ERV=params['z_ERV'],params['ERV']
Q0, Z0 = np.meshgrid(q0_array, Z0_array)
index_z0=np.argmin(abs(Z0_array-z0))

plt.figure(figsize=(10, 6))
plt.contourf(Q0, Z0, thresholds_array.T, levels=20, cmap='viridis')
plt.colorbar(label='Threshold, W')
plt.xlabel('Axial pump number,q0')
plt.ylabel('Pump position Z0, mm')
plt.title('Thresholds as a function of q0 and Z0')
plt.grid(True)
plt.show()

#%%
plt.figure(2)
plt.title(f'for Z0={Z0_array[index_z0]} mm')
plt.plot(q0_array, thresholds_array[:,index_z0],'o')
plt.xlabel('q0')
plt.ylabel('Threshold , W')
plt.show()

plt.figure(3)
plt.plot(Z0_array, thresholds_array[q0,:],'o')
plt.xlabel('Z0, mm')
plt.ylabel('Threshold for q0={}, W'.format(q0))
plt.show()

plt.figure(4)
plt.plot(z_ERV,ERV)
plt.xlabel('Position, mm')
plt.ylabel('Effective radius variation, nm')
plt.show()
