# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 12:31:27 2025

@author: Алена, 
правки - Илья
"""

__date__='2026.12.07'
__version__='3.0'
# 3.0: input in mm and ERV (nm): z_ERV, Z_taper, CouplingWidth, RadiusFiber in mm; C2, ImD in mm/s;
#      ERV in nm (convention delta_lambda/lambda = ERV/(n*R_0)) instead of the radius variation dr in mkm.
#      Internally the calculation is done in mkm as before.

# -*- coding: utf-8 -*-
import numpy as np
from scipy.special import airy
from scipy.integrate import quad
from scipy.linalg import eig,eigh
import warnings
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from contextlib import contextmanager

@contextmanager
def suppress_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        try:
            warnings.simplefilter("ignore", category=np.exceptions.ComplexWarning)
        except AttributeError:
            warnings.simplefilter("ignore", category=np.ComplexWarning)
        yield
        
c = 299792458 * 1e6
chi = 2.5e-10
EPSILON_0 = 8.85e-18



class SNAP_nonlinear_system:
    def __init__(self, params,dim_space=2**12):
        """
        

        
        Parameters:
        params (dict): Dictionary containing all system parameters. ALL LENGTHS IN MM:
            delta_0 (float): intrinsic losses, s^-1 (measured in experiment)
            delta_c (float): taper coupling losses, s^-1
            Gamma (float): internal losses of the resonator, s^-1 (if absent, equal to delta_0)
              or, instead of delta_0 and delta_c:
            C2, ImD (float): taper parameters, mm/s
            Z_taper (float): taper position along z, mm
            CouplingWidth (float): half-width of the taper in the constriction (sigma of the Gaussian), mm
            q0 (int): pump axial mode number (counting from 0); modes are numbered by increasing frequency
                      (decreasing wavelength) of the axial spectrum, see calculate_modes
            mu_max (int): maximum sideband number taken into account
            P_max (float): maximum pump power for the threshold search, W
            m_val (int): azimuthal number
            RadiusFiber (float): fiber radius, mm
            z_ERV (array): z-points of the ERV profile, mm
            ERV (array): effective radius variation at z_ERV, nm
                         (convention delta_lambda/lambda = ERV/(n*R_0), as in SNAP_model)
        dim_space: number of points of the uniform grid on which ERV is interpolated
        """
        # Extract parameters
        if 'z_dr' in params or 'dr' in params:
            raise KeyError("'z_dr' and 'dr' (mkm) are replaced by 'z_ERV' (mm) and 'ERV' (nm), see the docstring")
        try:
            self._C2_um=params['C2']*1e3 # mm/s -> mkm/s
            self._ImD_um=params['ImD']*1e3
            self.Gamma = params['Gamma']
        except KeyError:
            self._C2_um=None
            self._ImD_um=None
            pass
        
        
        try:
            self.delta_0 = params['delta_0']
            self.delta_c = params['delta_c']
            try:
                self.Gamma = params['Gamma']
            except KeyError:
                print('Gamma is set equal to delta_0')
                self.Gamma = self.delta_0
        except KeyError:
            self.delta_0=None
            self.delta_c=None
            pass
        


        
        self.Z_taper = params['Z_taper'] # mm
        self.q0 = params['q0']
        self.mu_max = params['mu_max']
        self.P_max = params['P_max']
        self.m_val = params['m_val']
        self.CouplingWidth = params['CouplingWidth'] # mm

        z_ERV = np.asarray(params['z_ERV'],dtype=float) # mm
        ERV_original = np.asarray(params['ERV'],dtype=float) # nm
        self.RadiusFiber = params['RadiusFiber'] # mm
        self._R_um = self.RadiusFiber*1e3
        # System constants
        
        self.t0 = 2.338107
        self.number_modes = 1
       
        

        
        
        self.omega_spectrum=None
        self.mode_distribs=None
        self.axial_number_of_modes=None
        
        # Create uniform z grid
        # Interpolate dr to uniform grid
        
        self.dim_space = dim_space
        zleft = np.min(z_ERV)
        zright = np.max(z_ERV)
        self.z = np.linspace(zleft, zright, self.dim_space) # mm
        self.SpaceStep = (zright - zleft) / (self.dim_space - 1) # mm
        self._z_um = self.z*1e3
        self._h_um = self.SpaceStep*1e3

        interp_func = interp1d(z_ERV, ERV_original, kind='linear', 
                              fill_value=0.0, bounds_error=False)
        self.ERV = interp_func(self.z) # nm
        
        
        self.omega = self.Azimuthal_Material_and_geom_DispersionApproximation(np.array([self.m_val]), 1, 1)
        ResonantL = c / self.omega * 2 * np.pi
        self.n = self.n_lambda(ResonantL)
        self.beta = self.omega * self.n / c
        
        self.coef_disp_mat = (1 + self.dn_omega(self.omega) * self.omega / self.n)
        # radius variation (mkm) used in the potential V=-2 beta^2 dr/R: dr=ERV/n
        self._dr_um = self.ERV*1e-3/np.atleast_1d(self.n)[0]
        
        self.I_vec = quad(self.Airy2(1), 0, self._R_um)[0] * 2 * np.pi / self.NormAiry(1)**2
        self.I_matrix = 2 * np.pi * quad(self.Airy4(1, 1, 1, 1), 0, self._R_um)[0] / self.NormAiry(1)**4
     
        
        
    # public parameters in mm (the calculation inside is done in mkm)
    @property
    def Z_taper(self):
        '''taper position, mm'''
        return self._Z_taper_um*1e-3

    @Z_taper.setter
    def Z_taper(self,value):
        self._Z_taper_um=value*1e3

    @property
    def CouplingWidth(self):
        '''half-width of the taper coupling function, mm'''
        return self._w_um*1e-3

    @CouplingWidth.setter
    def CouplingWidth(self,value):
        self._w_um=value*1e3

    @property
    def C2(self):
        '''taper parameter C2, mm/s'''
        return None if self._C2_um is None else self._C2_um*1e-3

    @C2.setter
    def C2(self,value):
        self._C2_um=None if value is None else value*1e3

    @property
    def ImD(self):
        '''taper parameter ImD, mm/s'''
        return None if self._ImD_um is None else self._ImD_um*1e-3

    @ImD.setter
    def ImD(self,value):
        self._ImD_um=None if value is None else value*1e3

    @property
    def L_eff_q0(self):
        '''effective length of the pump mode (max|Z|=1), mm'''
        return self._L_eff_q0_um*1e-3

    @property
    def V_eff_q0(self):
        '''effective volume of the pump mode, mm^3'''
        return self._V_eff_q0_um*1e-9

    def Airy2(self, i):
        def func(x):
            arg = -(2 * self.beta[i-1]**2 / self._R_um)**(1/3) * (x - self._R_um) - self.t0
            airy_val = airy(arg)[0]
            return x * airy_val**2
        return func

    def Airy4(self, m1, m2, m3, m4):
        def func(x):
            args = [
                -(2 * self.beta[i-1]**2 / self._R_um)**(1/3) * (x - self._R_um) - self.t0
                for i in [m1, m2, m3, m4]
            ]
            airy_vals = [airy(arg)[0] for arg in args]
            return x * airy_vals[0] * airy_vals[1] * airy_vals[2] * airy_vals[3]
        return func

    def calculate_modes(self):
        aa=0
        c = 299792458 * 1e6
        ResOmega = self.omega / (2 * np.pi)
        omega_spectrum_all = np.array([])
        omega_spectrum_az = np.zeros((self.number_modes, 300))
        
        for i in range(self.number_modes):
            if len(self.n) > 1:
                beta = 2 * np.pi * self.n[i] * ResOmega[i] / c
            else:
                beta = 2 * np.pi * self.n * ResOmega[i] / c
            
            VCons = -2 * beta**2 / self._R_um * self._dr_um
            Function_spectrum, E_spectrum = self.Potential_static_spectrum_omega_power(VCons, self.dim_space, self._h_um, 0)
            
            part_omega_spectrum = 1 / self.coef_disp_mat[i] * ResOmega[i] / (2 * beta**2) * E_spectrum
            
            if aa == 0:
                index = np.where(part_omega_spectrum > 0)
                part_omega_spectrum = part_omega_spectrum[part_omega_spectrum > 0]
                Function_spectrum= np.transpose(np.transpose(Function_spectrum)[index])
                
            
            new_spectrum = (-part_omega_spectrum + ResOmega[i]) / 1e12
            index_2 = np.argsort(new_spectrum)
            omega_spectrum_all = np.concatenate((omega_spectrum_all, np.sort(new_spectrum)))
            # omega_spectrum_az[i, :len(part_omega_spectrum)] = new_spectrum
            Function_spectrum= np.transpose(np.transpose(Function_spectrum)[index_2])
            Function_spectrum= np.transpose(np.transpose(Function_spectrum)[index_2])
            self.omega_spectrum  = omega_spectrum_all
            self.mode_distribs=Function_spectrum/np.max(abs(Function_spectrum),axis=0)
            self.mode_distribs=self.mode_distribs[:,::-1]
            print('Amount of axial modes is {}'.format(len(self.omega_spectrum)))
            
            self.axial_number_of_modes=len(self.omega_spectrum)
            return omega_spectrum_all, omega_spectrum_az, Function_spectrum #  Function_spectrum - распределение амплитуд мод . номер столбца - номер аксиальной моды
    # omega_spectrum_az массив частот аксиальных мод, для каждой азимутальной

    def get_FSR(self):
        diff=np.diff(self.omega_spectrum)
        return diff
        
        
    def get_Dint(self,pump_mode, number_of_modes=None):
        '''
        return Dint in GHz
        '''
        if self.axial_number_of_modes==None:
            self.axial_number_of_modes=len(self.omega_spectrum)
        diff=np.diff(self.omega_spectrum)
        FSR=(diff[pump_mode]+diff[pump_mode-1])/2
        linspace=np.arange(0,self.axial_number_of_modes)-pump_mode
        mu_by_FSR=(linspace)*(np.ones(np.shape(self.omega_spectrum)).T*FSR).T
        Dint=self.omega_spectrum-mu_by_FSR-self.omega_spectrum[pump_mode]
        return Dint
    
        
    def Azimuthal_Material_and_geom_DispersionApproximation(self, m, p, P):
        t = [-2.33810741, -4.08794944, -5.52055983, -6.78670809, -7.94413359,
             -9.02265085, -10.04017, -11.00852430, -11.93601556, -12.82877675]
        c = 299792458 * 1e6
        a = t[p-1]
        
        A = [0.6961663, 0.4079426, 0.8974794]
        B = [0.0684043, 0.1162414, 9.896161]
        
        s = np.zeros(len(m))
        
        def equation(x_val, m_val):
            n_q = 1 + sum(A[i] * x_val**2 / (x_val**2 - B[i]**2) for i in range(3))
            P_val = 1 if P == 1 else 1 / n_q**2
            
            T = (m_val - a * (m_val/2)**(1/3) + 
                 (3/20) * a**2 * (m_val/2)**(-1/3) + 
                 (a**3 + 10)/1400 * (m_val/2)**(-1) - 
                 a * (479 * a**3 - 40)/504000 * (m_val/2)**(-5/3) - 
                 a**2 * (20231 * a**3 + 55100)/129360000 * (m_val/2)**(-7/3))
            
            lhs = 2 * np.pi * np.sqrt(n_q) * self._R_um / x_val
            rhs = (T - np.sqrt(n_q) * P_val / np.sqrt(n_q - 1) + 
                  a * (3 - 2 * P_val**2) * P_val * n_q**(3/2) * (m_val/2)**(-2/3) / 
                  (6 * (n_q - 1)**(3/2)) - 
                  n_q * P_val * (P_val - 1) * (P_val**2 * n_q + P_val * n_q - 1) * 
                  (m_val/2)**(-1) / (4 * (n_q - 1)**2))
            
            return lhs - rhs
        
        for i, m_val in enumerate(m):
            try:
                sol = fsolve(lambda x: equation(x, m_val), x0=1.5)
                s[i] = float(sol[0])
            except Exception as e:
                warnings.warn(f"Error solving for m={m_val}: {str(e)}")
                s[i] = np.nan
        
        s = c / s * 2 * np.pi
        return s

    def dn_omega(self, omega):
        c = 299792458 * 1e6
        A = [0.6961663, 0.4079426, 0.8974794]
        B = [0.0684043, 0.1162414, 9.896161]
        
        dn = 0.0
        for i in range(3):
            term = A[i] * B[i]**2 / ((2 * np.pi * c / omega)**2 - B[i]**2)**2
            dn += term
        
        return (2 * np.pi * c)**2 * dn / self.n / omega**3

    def n_lambda(self, lambda_):
        A = [0.6961663, 0.4079426, 0.8974794]
        B = [0.0684043, 0.1162414, 9.896161]
        
        n_q = 1
        for i in range(3):
            n_q += A[i] * lambda_**2 / (lambda_**2 - B[i]**2)
        
        return np.sqrt(n_q)

    def NormAiry(self, i):
        x = np.linspace(0, self._R_um, 1000)
        arg = -(2 * self.beta[i-1]**2 / self._R_um)**(1/3) * (x - self._R_um) - self.t0
        func = airy(arg)[0]
        return np.max(func)
  
    def Potential_static_spectrum_omega_power(self, V, dim, h, aa):
        main_diag = -2 * np.ones(dim)
        off_diag = np.ones(dim - 1)
        
        M = (np.diag(main_diag) + 
              np.diag(off_diag, -1) + 
              np.diag(off_diag, 1)) / h**2 - np.diag(V)
        
        if aa != 0:
            M[0, -1] = 1 / h**2
            M[-1, 0] = 1 / h**2
        
        E, R = eigh(M)
        return R, E



 
 
    def plot_modes_distribs(self,mode_numbers=None):
        if self.mode_distribs is None:
            self.calculate_modes()
        plt.figure()
        plt.plot(self.z, self.ERV,color='black')
        plt.xlabel('Position, mm')
        plt.ylabel('ERV, nm')
        plt.twinx(plt.gca())
        # plt.plot(x_ERV,psi_distribs[5]**2)
        if mode_numbers==None:
            for psi in self.mode_distribs.T:
                plt.plot(self.z,abs(psi/np.max(psi))**2)
        else:
            for n in mode_numbers:
                plt.plot(self.z,abs(self.mode_distribs[:,n]/np.max(self.mode_distribs[:,n]))**2)
        plt.ylabel('Intensity')
 
    def calculate_pump_mode_params(self):
        # Calculate integrals
          
        self.pump_mode_distrib = self.mode_distribs[:,self.q0]
        # self.pump_mode_distrib = pump_mode_distrib/np.max(abs(pump_mode_distrib))
        
        # Calculate effective length and volume
        self._L_eff_q0_um = (np.abs( self.pump_mode_distrib[0])**2 / 2 + 
                   np.abs( self.pump_mode_distrib[-1])**2 / 2 + 
                   np.sum(np.abs( self.pump_mode_distrib[1:-1])**2)) * self._h_um
        self._V_eff_q0_um = self.I_vec * self._L_eff_q0_um
        
        f = (np.exp(-((self._z_um - self._Z_taper_um) / self._w_um)**2 / 2) / 
             np.sqrt(2 * np.pi) / self._w_um)/ self._h_um
        
        # calculate coupling and q-factor parameters
        if self._C2_um==None:
            self._C2_um = self.delta_c *  self._L_eff_q0_um / np.sum( self.pump_mode_distrib**2 * f) 
            self._ImD_um = (self.delta_0+self.delta_c-self.Gamma)  *self._L_eff_q0_um / np.sum( self.pump_mode_distrib**2 * f)   # 1. A. Y. Kolesnikova and I. D. Vatnik, "Theory of nonlinear whispering-gallery-mode dynamics in surface nanoscale axial photonics microresonators," Phys. Rev. A 108, 033506 (2023).
            
        elif self.delta_0==None:
            self.delta_0=(self._ImD_um-self._C2_um) / (self._L_eff_q0_um / np.sum( self.pump_mode_distrib**2 * f) )+self.Gamma
            self.delta_c=self._C2_um / (self._L_eff_q0_um / np.sum( self.pump_mode_distrib**2 * f) )
        
            
            
            
            
        
        
        # Calculate nonlinear coefficients
        g0 = (3 * self.omega[0] * chi * self.I_matrix / 
              self._V_eff_q0_um / self.coef_disp_mat[0] / 2 / self.n[0]**2)
        self.g0 = g0 * ( self.pump_mode_distrib[0]**4 / 2 + 
                   self.pump_mode_distrib[-1]**4 / 2 + 
                   np.sum( self.pump_mode_distrib[1:-1]**4)) * self._h_um
        
        
        P_threshold_nonlinear_effect = ((self.delta_0+self.delta_c)**3 / self.delta_c * EPSILON_0 * 
                                       self.n[0]**2 * self._V_eff_q0_um / self.g0 * 2)
        
        print(f"P_thr_nonl = {P_threshold_nonlinear_effect} W")
        return P_threshold_nonlinear_effect

        
      
        
    # @njit
    def find_min_positive_threshold(self):
        '''
        Calculate minimum positive threshold power for modulation instability
        '''
 
        P_threshold_nonlinear_effect=self.calculate_pump_mode_params()
        # Coupling function
        coupling_function = (np.exp(-((self._z_um - self._Z_taper_um) / self._w_um)**2 / 2) / 
              np.sqrt(2 * np.pi) / self._w_um)
      
        with suppress_warnings():  
            
            PP = np.arange(0.005, self.P_max + 0.01, 0.005)
            AA = np.zeros((len(PP), self.mu_max))
            DW = np.zeros((len(PP), self.mu_max))
            P_th = np.empty((len(PP), self.mu_max))
            P_th[:]=np.nan
            
            for m, P in enumerate(PP):
                ResOmega = self.omega_spectrum
                num = self.q0
                range_mode = np.arange(0, len(ResOmega))
                range_mode = range_mode - num
                fsr = -(ResOmega[num - 1] - ResOmega[num+1]) / 2
                
                D_in = (ResOmega - ResOmega[num] - 
                       fsr * (range_mode - range_mode[num])) * 2 * np.pi * 1e12
                
                for mu in range(1, self.mu_max + 1):
                    
                    q_plus = self.q0 + mu
                    q_minus = self.q0 - mu
                    if (q_plus>self.axial_number_of_modes) or (q_minus<0):
                        continue
                    
                    Z1 = self.mode_distribs[:, q_plus]
                    # Z1 = Z1 / np.max(np.abs(Z1))  # моды уже нормированы на единицу
                    Z2 = self.mode_distribs[:,q_minus]
                    # Z2 = Z2 / np.max(np.abs(Z2))
                    
                    # Calculate effective lengths
                    L_eff_q_plus = (Z1[0]**2 / 2 + 
                                    Z1[-1]**2 / 2 + 
                                    np.sum(Z1[1:-1]**2)) * self._h_um
                    L_eff_q_minus = (Z2[0]**2 / 2 + 
                                     Z2[-1]**2 / 2 + 
                                     np.sum(Z2[1:-1]**2)) * self._h_um
                    
                    # Calculate nonlinear coefficients
                    g1 = (3 * self.omega * chi * self.I_matrix / 
                          (self.I_vec * L_eff_q_plus) / self.coef_disp_mat / 2 / self.n**2)
                    delta1 = (self._ImD_um * np.sum(Z1**2 * coupling_function) * self._h_um / 
                              L_eff_q_plus + self.Gamma)
                    delta2 = (self._ImD_um * np.sum(Z2**2 * coupling_function) * self._h_um / 
                              L_eff_q_minus + self.Gamma)
                    
                    g11 = g1 * ( self.pump_mode_distrib[0]**2 * Z1[0]**2 / 2 + 
                                self.pump_mode_distrib[-1]**2 * Z1[-1]**2 / 2 + 
                                np.sum( self.pump_mode_distrib[1:-1]**2 * Z1[1:-1]**2)) * self._h_um
                    g12 = g1 * ( self.pump_mode_distrib[0]**2 * Z1[0] * Z2[0] / 2 + 
                                self.pump_mode_distrib[-1]**2 * Z1[-1] * Z2[-1] / 2 + 
                                np.sum( self.pump_mode_distrib[1:-1]**2 * Z1[1:-1] * Z2[1:-1])) * self._h_um
                    
                    g2 = (3 * self.omega * chi * self.I_matrix / 
                          (self.I_vec * L_eff_q_minus) / self.coef_disp_mat / 2 / self.n**2)
                    g22 = g2 * ( self.pump_mode_distrib[0]**2 * Z2[0]**2 / 2 + 
                                self.pump_mode_distrib[-1]**2 * Z2[-1]**2 / 2 + 
                                np.sum( self.pump_mode_distrib[1:-1]**2 * Z2[1:-1]**2)) * self._h_um
                    g21 = g2 * ( self.pump_mode_distrib[0]**2 * Z1[0] * Z2[0] / 2 + 
                                self.pump_mode_distrib[-1]**2 * Z1[-1] * Z2[-1] / 2 + 
                                np.sum( self.pump_mode_distrib[1:-1]**2 * Z1[1:-1] * Z2[1:-1])) * self._h_um
                    
                    Disp = (D_in[self.q0 + mu] + D_in[self.q0 - mu]) / 2
                    
                    F = np.sqrt(P * self.delta_c / (self.I_vec *  self._L_eff_q0_um) / np.squeeze(self.n)**2 / EPSILON_0) # scalar, otherwise A_vals becomes 2D
                    A_vals = np.linspace(np.sqrt(delta1 * delta2) / np.sqrt(g12 * g21), 
                                        F**2 / (self.delta_c+self.delta_0)**2, 100).ravel() # 1D even if g or n are arrays of length 1
                    
                    # Calculate frequency deviations
                    dW5_new = (-(g11 + g22) * A_vals + Disp + 
                              (delta1 + delta2) * np.sqrt((g12 * g21 * A_vals**2 - delta1 * delta2) / delta1 / delta2) / 2)
                    dW6_new = (-(g11 + g22) * A_vals + Disp - 
                              (delta1 + delta2) * np.sqrt((g12 * g21 * A_vals**2 - delta1 * delta2) / delta1 / delta2) / 2)
                    dW1 = -self.g0 * A_vals + np.sqrt(F**2 / A_vals - (self.delta_c+self.delta_0)**2)
                    
                    # Find intersection points
                    for j in range(len(A_vals) - 1):
                        if ((dW1[j] > dW6_new[j] and dW1[j+1] < dW6_new[j+1]) or 
                            (dW1[j] < dW6_new[j] and dW1[j+1] > dW6_new[j+1])):
                            DW[m, mu-1] = (dW1[j] + dW1[j+1]) / 2
                            AA[m, mu-1] = (A_vals[j] + A_vals[j+1]) / 2
                            P_th[m, mu-1] = P
                        elif ((dW1[j] > dW5_new[j] and dW1[j+1] < dW5_new[j+1]) or 
                              (dW1[j] < dW5_new[j] and dW1[j+1] > dW5_new[j+1])):
                            DW[m, mu-1] = (dW1[j] + dW1[j+1]) / 2
                            AA[m, mu-1] = (A_vals[j] + A_vals[j+1]) / 2
                            P_th[m, mu-1] = P
                if not np.any(np.isnan(P_th[m,:])):
                    break
            
        # Find minimum positive threshold
        
        positive_P_th = np.where(P_th > 0, P_th, np.nan)
        if np.any(~np.isnan(positive_P_th)):

            idx = np.unravel_index(np.nanargmin(positive_P_th), positive_P_th.shape)
            min_P_th=positive_P_th[idx]
            mu_min_P_th=idx[1]+1
            print(f"P_thr_MI = {min_P_th} W for sideband={mu_min_P_th}")
            return min_P_th,mu_min_P_th,P_threshold_nonlinear_effect

            
        else:
            print("No positive thresholds found")
            return None,None,P_threshold_nonlinear_effect
        
if __name__ == "__main__":
    
    h_width=3 # mm
    MaxERV=14.4 # nm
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
    ERV+=np.random.random(len(z_ERV))*0.7
    
    plt.figure()
    plt.plot(z_ERV,ERV)
    
    
    params = {
    'delta_0': 7e6, #total losses s^-1
    'delta_c': 7e6, # taper coupling, s^-1
    'Gamma': 4e6, # internal losses of the resonator, s^-1
    'Z_taper': 0, #   Taper position along z, mm
    'q0': 100, # Pump axial mode number (counting from 0)
    'mu_max': 3, # maximum detuning that is taken into account
    'P_max': 1, # Desired power threshold
    'm_val': 354, # azimuthal number
    'CouplingWidth': 1e-3, #  half-width of the taper in the constriction (half-width of the Gaussian function), mm
    'RadiusFiber':62.5e-3, # Fiber radius, mm
    'z_ERV': z_ERV,  # grid for ERV in mm. Note that internal interpolation will be applied!
    'ERV': ERV,         # ERV, nm
    # 'C2':33887358.69186023, # mm/s
    # 'ImD':33887358.69186023
    }
    
    # Создание и запуск системы
    SNAP = SNAP_nonlinear_system(params)
    SNAP.calculate_modes()
    min_threshold = SNAP.find_min_positive_threshold()
