# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 15:10:46 2026

@author: Илья
"""

from SNAP import SNAP_model
import numpy as np
import matplotlib.pyplot as plt

N=1000
lambda_0=1500
R_0=0.1 # mm
n=1.44
# delta_R_0=0
delta_R_0=1e-5*(1+0.3) # mm

h_width=0.16 # mm
MaxERV=10 # nm



MaxERV+=delta_R_0*1e6*R_0/(R_0+MaxERV*1e-6)
R_0+=delta_R_0
FSR_azimuthal=3e8/2/np.pi/R_0/n/1e6 # GHz


alpha=0.25
z=np.linspace(-h_width*1.7, h_width*1.7,num=N) # mm
# ERV=np.zeros(len(z))

# ERV[np.abs(z) <= h_width/2] = MaxERV*(1-(z[np.abs(z) <= h_width/2]/h_width)**2)
ERV = MaxERV*(1-(z/h_width)**2+alpha*(z/h_width)**4) # nm
ERV[np.abs(z)>h_width*np.sqrt(2)]=0 # outside the (double) zeros of the polynomial at alpha=0.25


wave_min,wave_max,res=lambda_0-0.01,lambda_0*(1+MaxERV*1e-6/R_0*1.1), 0.4e-4


lambda_array=np.arange(wave_min,wave_max,res)


model=SNAP_model.SNAP(z,ERV,lambda_array,lambda_0=lambda_0,res_width=1e-4,R_0=R_0)
model.set_taper_params(absS=np.sqrt(0.8),phaseS=0.0,ReD=0.00,ImD_exc=0e-3,Csquared=0.01) # 1/mm
# fig=model.plot_spectrogram(plot_ERV=True,scale='log')
model.find_modes()
print(model.mode_number)
model.calculate_mode_lengths()
# print(model.mode_lengths[30])
# plt.xlim((-150,150))
model.plot_ERV()
model.plot_spectrum(0,scale='log')
FSR_axial=model.get_FSR(5)[0]

print(f'R_0={R_0}, FSR_axial={FSR_axial:.4f} GHz,FSR_azimuthal = {FSR_azimuthal:.4f} GHz')

# plt.xlim((1552.46,1552.5))
# print(SNAP.find_modes())
# print(SNAP.critical_Csquared())
#%%
m_distrib=model.mode_distribs[1]
plt.figure()
plt.plot(z,m_distrib**2)



    

