# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 11:02:54 2025

@author: nikolay_aprelov


based on: Capillary-Type Microfluidic Sensors Based on Optical Whispering Gallery Mode Resonances
A. Meldrum∗ and F. Marsiglio Department of Physics, University of Alberta, Edmonton, AB, T6G2E1, Canada Microfluidic

"""
# import warnings
import numpy as np
from scipy import special
import matplotlib.pyplot as plt
from Numerical_resonances_wavelengths_capillary_and_cylinder import resonance_capillary, RefInd, SellmeierCoefficientsCalculating

def E_capillary(R1, R2, n1, n_mat, n3, k_0, m, p, r, pol, dispersion = 'False', sellmeier_coeffs = None):
    
    '''

    Parameters
    ----------
    R1 : float
        inner radius in mkm.
    R2 : float
        outer radius in mkm.
    n1 : float
        refractive index of the internal environment.
    n_mat : float
        refractive index of the capillary tube matherial.
    n3 : float
        refractive index of the external environment.
    k_0 : complex float
        resonance wavenumber
    m : int
        azimuthal number.
    p : int
        radial number.
    r : float
        grid of radii in mkm.

    Returns
    -------
    E: np.array of complex floats
            complex radial distribution of the electric field.
    '''

    J = special.jv
    J_der = special.jvp
    Y = special.yv
    Y_der = special.yvp
    
    H1 = lambda a,b: J(a,b) + 1j*Y(a,b)
    H1_der = lambda a,b: J_der(a,b) + 1j*Y_der(a,b)
    H2 = lambda a,b: J(a,b) - 1j*Y(a,b)
    H2_der = lambda a,b: J_der(a,b) - 1j*Y_der(a,b)
    
    if dispersion:
        if not sellmeier_coeffs:
            sellmeier_coeffs = SellmeierCoefficientsCalculating('SiO2', 20)
        n2 = RefInd(2*np.pi/k_0*1e3, sellmeier_coeffs)
    else:
        n2 = n_mat
    
    if pol == 'TE':
        
        B = ((n2*J(m, n1*k_0*R1)*H1_der(m, n2*k_0*R1) - n1*J_der(m, n1*k_0*R1)*H1(m, n2*k_0*R1))/
             (-n2*J(m, n1*k_0*R1)*H2_der(m, n2*k_0*R1) + n1*J_der(m, n1*k_0*R1)*H2(m, n2*k_0*R1)))
        A = (B*H2(m, n2*k_0*R1) + H1(m, n2*k_0*R1))/J(m, n1*k_0*R1)
        D = (B*H2(m, n2*k_0*R2) + H1(m, n2*k_0*R2))/H1(m, n3*k_0*R2)
        
    elif pol == 'TM':
        B = ((n1*J(m, n1*k_0*R1)*H1_der(m, n2*k_0*R1) - n2*J_der(m, n1*k_0*R1)*H1(m, n2*k_0*R1))/
              (-n1*J(m, n1*k_0*R1)*H2_der(m, n2*k_0*R1) + n2*J_der(m, n1*k_0*R1)*H2(m, n2*k_0*R1)))
        A = ((B*H2_der(m, n2*k_0*R1) + H1_der(m, n2*k_0*R1))/J_der(m, n1*k_0*R1))*(n1/n2)
        D = ((B*H2_der(m, n2*k_0*R2) + H1_der(m, n2*k_0*R2))/H1_der(m, n3*k_0*R2))*(n3/n2)
    else:
        raise ValueError('Wrong polarization type.')
        
    if any([np.isnan(A), np.isnan(B),np.isnan(D),np.isinf(A),np.isinf(B),np.isinf(D)]):
        # warnings.warn('Error in calculations, capillary is too thick. Instead, the field distribution in the cylinder is used.')
        # Будто тут можно вернуть распределение для цилиндра 
        raise ValueError('Error in calculations, capillary is too thick. Use the field distribution of the cylinder instead.')
    
    def make_E_capillary(A,B,D,k_0, x):
        if pol == 'TE':
            if x <= R1:
                return(A*J(m, n1*k_0*x))
            elif R1 < x < R2:
                return(B*H2(m, n2*k_0*x) + H1(m, n2*k_0*x))
            else:
                return(D*H1(m, n3*k_0*x))
        else:
            # Equation (22) from A. Meldrum
            if x <= R1:
                return((-m/(n1**2*k_0*x))*A*J(m, n1*k_0*x))
            elif R1 < x < R2:
                return((-m/(n2**2*k_0*x))*(B*H2(m, n2*k_0*x) + H1(m, n2*k_0*x)))
            else:
                return((-m/(n3**2*k_0*x))*D*H1(m, n3*k_0*x))
    E = np.array([make_E_capillary(A,B,D,k_0,i) for i in r])
    return(E)


# def E_WGM_resonator(R1, R2, n1, n2, n3, k_0, m, p, r, pol = 'TE'):
#     if R1 == 0:
#         return(E_cylinder(R2,n2, m, p, r, pol))
#     else:
#         return(E_capillary(R1, R2, n1, n2, n3, k_0, m, p, r))




if __name__ == "__main__":

    R1 = 62
    R2 = 65
    n1 = 1.33
    n2 = 1.444
    n3 = 1
    m = 355
    
    p = 3
    pol = 'TE'
    
    wl, k_0 = resonance_capillary(R1, R2, n1, n2, n3, m, p, pol, dispersion = False, plot_eigen_eq=False)
    # print('res = ', 2*np.pi/np.abs(k_0)*1e3)
    Rarray = np.arange(R1-10, R2+10, 1e-3)
    I = np.abs(E_capillary(R1, R2, n1, n2, n3, k_0, m, p, Rarray, pol, dispersion = False)**2)
    
    
    # plt.figure()
    plt.rc('font', size = 20)
    plt.plot(Rarray, I/np.sum(I), label = f'Microtube p = {p}')
    plt.axvline(R1, c = 'r', linestyle = ':')
    plt.axvline(R2, c = 'r', linestyle = ':')
    plt.xlabel('Radius, mkm')
    plt.ylabel('Normalized intensity, arb.un')
    plt.legend()
    
    

