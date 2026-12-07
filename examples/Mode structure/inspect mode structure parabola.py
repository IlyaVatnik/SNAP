from SNAP import SNAP_model
import numpy as np
import matplotlib.pyplot as plt

N=3000
lambda_0=1500
R_0=62.5e-3 # mm

h_width=8 # mm


MaxERV=1 # nm
z=np.linspace(-h_width*0.7, h_width*0.7,num=N) # mm
ERV=np.zeros(len(z))
indexes=np.abs(z) <= h_width/2
ERV[np.abs(z) <= h_width/2] = MaxERV*(1-(z[np.abs(z) <= h_width/2]/h_width*2)**2)
length_of_steepness=0.2 # mm
mask1 = (z > h_width/2) & (z <= h_width/2 + length_of_steepness)
# ERV[mask1] = np.linspace(MaxERV, 0, np.sum(mask1))
mask2= (z <- h_width/2) & (z>= -h_width/2 - length_of_steepness)
# ERV[mask2] = np.linspace(0, MaxERV, np.sum(mask2))
cone=0.00001 # nm/mm
ERV+=cone*(z-np.min(z))
ERV+=np.random.random(len(z))*MaxERV*0.05


wave_min,wave_max,res=lambda_0-0.01,lambda_0*(1+MaxERV*1e-6/R_0*1.1), 0.2e-4


lambda_array=np.arange(wave_min,wave_max,res)


model=SNAP_model.SNAP(z,ERV,lambda_array,lambda_0=lambda_0,res_width=1e-4,R_0=R_0)
model.set_taper_params(absS=np.sqrt(0.8),phaseS=0.0,ReD=0.00,ImD_exc=0e-3,Csquared=0.01) # 1/mm
# fig=model.plot_spectrogram(plot_ERV=True,scale='log')
# model.plot_ERV()
#%%
model.find_modes()
print(model.mode_number)
model.calculate_mode_lengths()
print(model.mode_lengths[30])
plt.xlim((-0.15,0.15))

model.plot_spectrum(0,scale='log')


# plt.xlim((1552.46,1552.5))
# print(SNAP.find_modes())
# print(SNAP.critical_Csquared())
#%%
m_distrib=model.mode_distribs[1]
plt.figure()
plt.plot(z,m_distrib**2)



    

