# -*- coding: utf-8 -*-
"""
Data from [1] Vitullo, D. L. P., Zaki, S., Jones, D. E., Sumetsky, M. and Brodsky, M., “Coupling between waveguides and microresonators: the local approach,” Opt. Express 28(18), 25908 (2020).

@author: Ilya
"""

import numpy as np
import matplotlib.pyplot as plt
from SNAP import SNAP_model

N=200
lambda_0=1552.21
wave_min,wave_max,res=1552.2,1552.6, 2e-4

x=np.linspace(-0.25,0.25,N) # mm
lambda_array=np.arange(wave_min,wave_max,res)

A=3.2744
sigma=0.1235934 # mm
p=1.1406
def ERV(x):
    return A*np.exp(-(x**2/2/sigma**2)**p)

ERV=np.array(list(map(ERV,x)))

SNAP=SNAP_model.SNAP(x,ERV,lambda_array,lambda_0=lambda_0,res_width=6e-5,R_0=0.038/2) # mm
SNAP.set_taper_params(absS=np.sqrt(0.9),phaseS=-0.05,ReD=25,ImD_exc=9,Csquared=25) # 1/mm
SNAP.plot_spectrogram(plot_ERV=False,scale='log')
plt.gcf().axes[0].set_ylim((1552.46,1552.5))
plt.xlim((-0.15,0.15))
SNAP.plot_spectrum(0,scale='log')

green_function_squared_at_0=SNAP._calculate_GreenFunction_squared_at_point(x0=0)
print(min(green_function_squared_at_0),max(green_function_squared_at_0))
SNAP.print_taper_params()
