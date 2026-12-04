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
R_0=100# mkm
n=1.44
# delta_R_0=0
delta_R_0=0.01*(1+0.3)

h_width=160 #mkm
MaxRadVar=10 # nm



MaxRadVar+=delta_R_0*1e3*R_0/(R_0+MaxRadVar*1e-3)
R_0+=delta_R_0
FSR_azimuthal=3e8/2/np.pi/R_0/n/1e3 # GHz


alpha=0.25
z_dr=np.linspace(-h_width*1.7, h_width*1.7,num=N)
# dr=np.zeros(len(z_dr))

# dr[np.abs(z_dr) <= h_width/2] = MaxRadVar*(1-(z_dr[np.abs(z_dr) <= h_width/2]/h_width)**2)
dr = MaxRadVar*(1-(z_dr/h_width)**2+alpha*(z_dr/h_width)**4)
indexes=np.argsort(abs(dr))[:2]
dr[:indexes[1]]=0
dr[indexes[0]:]=0


wave_min,wave_max,res=lambda_0-0.01,lambda_0*(1+MaxRadVar*1e-3/R_0*1.1), 0.4e-4


lambda_array=np.arange(wave_min,wave_max,res)


model=SNAP_model.SNAP(z_dr,dr,lambda_array,lambda_0=lambda_0,res_width=1e-4,R_0=R_0)
model.set_taper_params(absS=np.sqrt(0.8),phaseS=0.0,ReD=0.00,ImD_exc=0e-3,Csquared=0.00001)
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
plt.plot(z_dr,m_distrib**2)



    

