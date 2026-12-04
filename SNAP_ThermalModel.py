# -*- coding: utf-8 -*-
"""
Created on Tue Apr 11 16:47:39 2023

@author: Илья
"""


__date__='2026.09.23'
__version__='1.7'

import numpy as np
from numba import njit
import importlib.util
from scipy import sparse
import scipy.linalg as la
import scipy.integrate as integrate
from scipy.interpolate import interp1d
from scipy.special import erf


import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import os,sys
import time
import pickle

# pathname = os.path.dirname(sys.argv[0])  
pathname=os.path.dirname(__file__)
EPSILON_0=8.85418781762039e-15 # F/mm, dielectric constant
LIGHT_SPEED=3e11 #mm/s, speed of light
SIGMA=0.92*5.6e-8*1e-6 #W/mm**2/K**4 Stephan-Boltzman constant
LASER_INITIAL_SPOT_RADIUS=3.5/2


def CO2_laser_spot_after_propogating(distance_propagated):
    '''
    distance_propagated - between the laser output and the plane under test
    '''
    z_R=np.pi*LASER_INITIAL_SPOT_RADIUS**2/10.6e-3  # axis that is not focused 
    laser_spot_radius=LASER_INITIAL_SPOT_RADIUS*np.sqrt(1+(distance_propagated/z_R)**2)
    return laser_spot_radius,z_R

def CO2_laser_spot_after_cylindrical_lens(distance_propagated,defocusing_shift=0,lens_focus=22):
    '''
    
    calculating parameteters after focusing with cylindrical lense, "distance_propagated" apart of laser output
    
    distance_propagated - between the laser output and the cylindrical lens
    
    defocusing_shift is the distance between the foucs and the plane under test
    '''
    
    z_R_y=np.pi*LASER_INITIAL_SPOT_RADIUS**2/10.6e-3
    laser_spot_radius_y=LASER_INITIAL_SPOT_RADIUS*np.sqrt(1+(distance_propagated/z_R_y)**2)
    alpha=lens_focus/np.sqrt((distance_propagated-lens_focus)**2+z_R_y**2)
    z_R_z=alpha**2*z_R_y
    laser_spot_radius_z=alpha*LASER_INITIAL_SPOT_RADIUS # mm, radius of the waist at the focus
    laser_spot_radius_z=laser_spot_radius_z*np.sqrt(1+(defocusing_shift/z_R_z)**2)
    return laser_spot_radius_y,laser_spot_radius_z,z_R_y,z_R_z



def make_uneven_grids(x_min,x_max,x_ERV_init,ERV_0_init,mode_resolution_x,thermal_x_step):
    x_ERV=np.arange(min(x_ERV_init)-0.3,max(x_ERV_init)+0.3,mode_resolution_x)
    ERV_0=np.interp(x_ERV, x_ERV_init, ERV_0_init)
    
    x=np.concatenate((np.arange(x_min,x_ERV[0],thermal_x_step),x_ERV[1:-1],np.arange(x_ERV[-1],x_max,thermal_x_step)))
    
    return x, x_ERV, ERV_0

def make_even_grids(x_min,x_max,x_ERV_init,ERV_0_init,ERV_x_step,thermal_x_step):
    x_ERV=np.arange(min(x_ERV_init)-0.3,max(x_ERV_init)+0.3,ERV_x_step)
    ERV_0=np.interp(x_ERV, x_ERV_init, ERV_0_init)
    x=np.arange(x_min,x_max,thermal_x_step)
    return x, x_ERV, ERV_0




@njit(fastmath=True)
def my_tridiagonal_solver(KSI_n_j,N_x,a,b,c,b0,c0,d0,a_last,b_last,d_last):
    Temps_next=np.zeros(N_x)
    alpha=np.zeros((N_x-1),np.float32)
    betta=np.zeros((N_x-1),np.float32)

    alpha[0]=-1*c0/b0
    betta[0]=d0/b0
    for j in range(0,N_x-2):
        alpha[j+1]= -a[j]/(b[j]+c[j]*alpha[j])
        betta[j+1]=(KSI_n_j[j]-c[j]*betta[j] )/(b[j]+c[j]*alpha[j])
    
    Temps_next[N_x-1]=(d_last - a_last*betta[N_x-2])/(b_last + a_last*alpha[N_x-2])
    
    for j in range(2,N_x+1): #сейчас записываем температуры справа налево
        Temps_next[N_x-j]=alpha[N_x-j]*Temps_next[N_x-j+1]+betta[N_x-j]
    return Temps_next


class SNAP_ThermalModel():
    def __init__(self, x:np.array,T_0:np.array,
                 r_out=62.5e-3, # mm
                 r_in=0, # mm
                 medium_name='fused_silica',
                 T_bound=20,
                 absorption=None, # 1/mm
                 boundary_left='dirichlet',
                 boundary_right='dirichlet'):
        '''
        Одномерная тепловая модель SNAP-микрорезонатора (волокна).

        Задаваемые параметры:
        x               - пространственная сетка вдоль оси волокна, в мм.
        T_0             - начальное распределение температуры, в градусах Цельсия.
        r_out           - внешний радиус волокна, в мм.
        r_in            - внутренний радиус волокна (0 для сплошного волокна, >0 для капилляра), в мм.
        medium_name     - имя файла материала из папки media_params (без расширения .py).
        T_bound         - температура границы/окружающей среды, в градусах Цельсия.
                          Используется как граничное значение в ГУ Дирихле и как опорная
                          температура среды в конвективных/радиационных потерях.
        absorption      - эффективный коэффициент объёмного поглощения материала (с учётом
                          поглощения на поверхности из-за водяной плёнки и т.п.), в 1/мм.
                          Если None, берётся объёмное поглощение материала из media_params.
        boundary_left   - тип ГУ на левом конце: 'dirichlet' (фикс. T_bound) или 'neumann' (нулевой поток dT/dx=0).
        boundary_right  - тип ГУ на правом конце: 'dirichlet' или 'neumann'.
        '''
        
        self.x=x
        self.N_x=np.size(x)
        self.T=np.asarray(T_0,np.float32)
        self.T_bound=T_bound
        self.boundary_left=1 if boundary_left=='neumann' else 0
        self.boundary_right=1 if boundary_right=='neumann' else 0

        
        self.r=r_out
        self.r_in=r_in
        
        self.active_cooling=False
        
        temp=importlib.util.spec_from_file_location("medium_name",os.path.join(pathname,'media_params',medium_name+'.py'))
        self.medium = importlib.util.module_from_spec(temp)
        self.medium_name=medium_name
        temp.loader.exec_module(self.medium)
        
        
        
        self.beta=self.medium.thermal_conductivity/self.medium.specific_heat_capacity/self.medium.density
        self.gamma=self.medium.heat_exchange/self.medium.specific_heat_capacity/self.medium.density*2*r_out/(r_out**2-r_in**2)
        self.delta=SIGMA/self.medium.specific_heat_capacity/self.medium.density*2*r_out/(r_out**2-r_in**2)    
            
        if absorption is None: # if no absorption specified, take the volumetric absorption of the material
            modal_heat_const=EPSILON_0*self.medium.refractive_index*LIGHT_SPEED*self.medium.absorption/2
        else:
            modal_heat_const=EPSILON_0*self.medium.refractive_index*LIGHT_SPEED*absorption/2
        # note that zeta should be muplyplied by Seff, depending on specific mode
        self.zeta=modal_heat_const/self.medium.density/self.medium.specific_heat_capacity/(np.pi*r_out**2) # without Seff!
        self.theta=1/(self.medium.specific_heat_capacity*np.pi*r_out**2*self.medium.density)
        
        self.thermal_optical_coefficient=self.medium.thermal_optical_coefficient
        
        self.delta_0=None
        self.delta_c=None
        
        self.recalculating_modes=False
        self.resonances_dynamics=None
        
        self.laser_pumping=False
        self.times=None
        self.pump_powers=None
        self.follow_resonance=False
        self.secondary_pump_powers=None
        
        self.CO2_positions=None
        self.CO2_powers=None
        self.CO2_laser_effective_source=None
        self.CO2_spot_radius_z=None
        
        self.core_heating=False
        self.core_powers=None
        self.core_position=None
        self.core_end_position=None
        self.core_alpha=None
        self.core_ESA_parameter=0.15
        self.core_splice_transmission=1.0
        
        '''
        for ERV estimation
        '''
        
        
        
    
    
    def set_active_cooling(self,active_heat_exchange,active_cooling_length):
        '''
        active_heat_exchange  - коэффициент теплообмена на охлаждаемых участках, в Вт/(мм**2*К).
        active_cooling_length - длина охлаждаемого участка с КАЖДОГО конца волокна, в мм
                                (суммарно охлаждается 2*active_cooling_length).
        '''
        self.active_cooling=True
        index=np.argmin(abs(self.x-(self.x[0]+active_cooling_length)))
        self.gamma_array=np.ones(len(self.x))*self.gamma
        self.gamma_array[0:index]=self.gamma/self.medium.heat_exchange*active_heat_exchange
        self.gamma_array[-index:]=self.gamma/self.medium.heat_exchange*active_heat_exchange
  
    
    # @njit(parallel=True)
    def estimate_ERV_through_relaxation(self):
        '''
        estimating ERV appearing during the whole process of heating
       
        Fast and correct vectorized version for estimating ERV.
        '''
        DefectsStrength = np.ones(len(self.x), dtype=np.float32)
        ERV_dynamics = np.zeros((len(self.times), len(self.x)), dtype=np.float32)
        
        # Precompute all dt values (times[ii+1] - times[ii] for ii in 0...N-2)
        dt_all = np.diff(self.times)  # length is len(times)-1
        
        for ii in range(len(self.times)-1):  # ii ranges from 0 to len(times)-2
            T = self.T_dynamics[ii+1]  # matches original: T_dynamics[1:] starts at index 1
            
            # Vectorized computation
            t_relaxation = self.medium.viscosity(T) / self.medium.Young_modulus
            exp_factor = np.exp(-dt_all[ii] / t_relaxation)
            
            mask = T > (self.medium.T_annealing - 200)
            DefectsStrength *= np.where(mask, exp_factor, 1.0)
            
            # ERV_dynamics[ii+1] because we're processing step ii but storing in ii+1
            ERV_dynamics[ii+1] = ((1.0 - DefectsStrength) * 
                                 self.medium.maximum_ERV_per_square_mm * 
                                 np.pi * self.r**2)
        
        final_ERV = (1.0 - DefectsStrength) * self.medium.maximum_ERV_per_square_mm * np.pi * self.r**2
        return final_ERV, ERV_dynamics


  
    def set_SNAP_parameters(self,x_ERV:np.array,ERV_0:np.array,intristic_losses,lambda_0):
        '''
        x_ERV            - плотная сетка (по x) для определения ERV (эффективной вариации радиуса), в мм.
        ERV_0            - начальный профиль ERV (до нагрева), в нм.
        intristic_losses - собственные потери резонатора, в 1/с.
        lambda_0         - рабочая длина волны, в нм.
        '''
        self.x_ERV=x_ERV
        self.ERV_0=ERV_0
        self.intristic_losses=intristic_losses # in 1/s
        
        dx=self.x_ERV[1]-self.x_ERV[0]
        N=np.size(self.x_ERV)-1
        self.Tmtx=-1/dx**2*sparse.diags([-2*np.ones(N+1),np.ones(N+1)[1:],np.ones(N+1)[1:]],[0,-1,1]).toarray()
                
        self.refractive_index =1.44
        self.k0=2*np.pi*self.refractive_index/(lambda_0*1e-6) # in 1/mm
        
        depth=2e-3 # mm
        self.Seff=depth*2*np.pi*self.r 
        self.lambda_0=lambda_0
        
        
        E,psi_distribs=self.solve_Shrodinger(ERV_0)
        
        self.resonances,self.delta_v=self.get_detunings_from_energies(E)
        
        self.psi_distribs=psi_distribs


        
    def set_external_CO2_laser_parameters(self,times,powers, positions,spot_radius_y,shift_y,spot_radius_z):
        '''
        times          - моменты времени, в с.
        powers         - мощность CO2-лазера, в Вт.
        positions      - положение лазера вдоль оси волокна, в мм.
        spot_radius_y  - радиус пятна лазера в поперечном (перпендикулярном цилиндру) направлении, в мм.
        shift_y        - сдвиг луча поперёк цилиндра, в мм.
        spot_radius_z  - радиус пятна лазера вдоль оси волокна, в мм.
        '''
        if self.times is None:
            self.times=times
        elif len(self.times)!=len(powers):
            print('error! Times already are set with different array size')
            return
        self.CO2_positions=positions # in mm
        self.CO2_powers=powers # in W
        self.CO2_spot_radius_z=spot_radius_z
        self.CO2_laser_effective_source=self.theta/np.sqrt(2*np.pi)/self.CO2_spot_radius_z*(erf((shift_y+self.r)*np.sqrt(2)/spot_radius_y)-erf((shift_y-self.r)*np.sqrt(2)/spot_radius_y))
        
        
    def set_core_heating_parameters(self,times,powers,core_position,core_end_position,absorption_db_per_m,ESA_parameter=0.15,splice_transmission=1.0):
        '''
        Нагрев управляющим светом, заведённым в легированную сердцевину волокна в точке "core_position".
        Свет распространяется в положительном направлении x и экспоненциально поглощается
        вдоль участка активной сердцевины, заканчивающегося в "core_end_position".

        times                - моменты времени, в с.
        powers               - мощность управляющего света, в Вт.
        core_position        - координата ввода света в сердцевину (место сварки/splice), в мм.
        core_end_position    - координата конца участка активной сердцевины, в мм.
        absorption_db_per_m  - коэффициент поглощения сердцевины, в дБ/м.
        ESA_parameter        - параметр поглощения из возбуждённого состояния (excited-state absorption), безразмерный.
        splice_transmission  - пропускание на месте сварки, безразмерный (0..1).
        '''
        if self.times is None:
            self.times=times
        elif len(self.times)!=len(times):
            print('error! Times already are set with different array size')
            return
        self.core_heating=True
        self.core_powers=powers
        self.core_position=core_position
        self.core_end_position=core_end_position
        self.core_alpha=absorption_db_per_m/4.34/1e3 # in 1/mm
        self.core_ESA_parameter=ESA_parameter
        self.core_splice_transmission=splice_transmission
        
        
    def set_pump_parameters(self,times,powers,wavelengths=None,detunings=None,mode_to_pump=None):
        '''
        times         - моменты времени, в с.
        powers        - мощность накачки, в Вт.
        wavelengths   - длины волн накачки, в нм. Если None, длина волны отслеживает резонанс (follow_resonance).
        detunings     - отстройки накачки от резонанса, в нм (используются, если wavelengths=None).
        mode_to_pump  - номер моды, в которую вводится накачка (используется, если wavelengths=None).
        '''
        self.recalculating_modes=True
        self.laser_pumping=True
        self.times=times 
        self.pump_powers=powers
        if wavelengths is None:
            self.follow_resonance=True
            self.pump_detunings=detunings
            self.mode_to_pump=mode_to_pump
            self.pump_wavelengths=np.zeros(len(times))
        else:
            self.pump_wavelengths=wavelengths
            self.follow_resonance=False
            self.pump_detunings=np.zeros(len(times))
        
    def set_secondary_pump_parameters(self,powers,wavelengths=None,detunings=None,mode_to_pump=None):
        '''
        powers        - мощность вторичной накачки, в Вт.
        wavelengths   - длины волн, в нм. Если None, используются detunings и mode_to_pump.
        detunings     - отстройки, в нм.
        mode_to_pump  - номер моды.
        '''
        self.secondary_pump_powers=powers
        if wavelengths is None:
            self.secondary_pump_detunings=detunings
            self.secondary_mode_to_pump=mode_to_pump
        else:
            self.secondary_pump_wavelengths=wavelengths
            
            
    
        
    def set_deltas(self,delta_0,delta_c):
        '''
        delta_0 - скорость затухания (собственные потери) резонатора, в 1/с.
        delta_c - скорость затухания через связь (coupling), в 1/с.
        '''
        self.delta_0=delta_0
        self.delta_c=delta_c
        
        
    def set_taper_parameters(self,taper_position,taper_C2,taper_ImD,taper_losses):
        '''
        taper_position - положение конуса (taper) вдоль оси волокна, в мм.
        taper_C2       - коэффициент связи конуса (C2).
        taper_ImD      - мнимая часть отстройки (ImD).
        taper_losses   - потери на конусе (taper losses).
        '''
        self.taper_position=taper_position
        self.taper_C2=taper_C2
        self.taper_ImD=taper_ImD
        self.taper_position_index=np.argmin(abs(self.x-self.taper_position))
        self.taper_losses=taper_losses
        
        
    
    # @jit(nopython=False)
    def solve_temper_model_with_source(self,dt:float,t_max:float,T:np.array,source:np.array):

        '''
        made by Arkady
        refactored by Ilya
        '''
        # dt=t_max/N_t
        t=0
        N_x=self.N_x
        #aj*U_n+1,j+1 +bj*U_n+1,j +cj*U_n+1,j-1=ksi_n - схема кранка-николcон
        """
        a=(-1*Beta*dt)/(2*dx*dx)
        c=a
        b=1+dt*Beta/(dx*dx)"""
        Temps_previous=T # массив температур
 
        
 
        #     heat capacity -120 +4.56*Temp-(7.38*1e-3)*np.power(Temp,2)+(6.59*1e-6)*np.power(Temp,3)-(3.05*1e-9)*np.power(Temp,4)+(5.72*1e-13)*np.power(Temp,5)
        

        
        #пользуемся гран условиями 
        #b0X0+c0X1=d0

      

        h_a=np.diff(self.x[1:])
        h_b=np.diff(self.x[:-1])
        a=(-1*self.beta*dt)/(2*h_a*h_a)
        c=(-1*self.beta*dt)/(2*h_a*h_b)
        b=1+0.5*dt*self.beta*(h_a+h_b)/(h_a*h_a*h_b)
        

        
        while t<t_max: #идем по времени
            t+=dt
            
            KSI_n_j=(1-0.5*self.beta*dt*(h_a+h_b)/(h_a*h_a*h_b))*Temps_previous[1:-1] +(self.beta*dt/(2*h_a*h_a))*Temps_previous[2:] +(self.beta*dt/(2*h_a*h_b))*Temps_previous[:-2] + dt*source[1:-1] \
                        -dt*(self.delta*(Temps_previous[1:-1]+273)**4-self.delta*(self.T_bound+273)**4)
            
            
            if self.active_cooling:
                KSI_n_j-=dt*self.gamma_array[1:-1]*(Temps_previous[1:-1]-self.T_bound )
                gamma_left=self.gamma_array[0]
                gamma_right=self.gamma_array[-1]
            else:
                KSI_n_j-=dt*self.gamma*(Temps_previous[1:-1]-self.T_bound )
                gamma_left=self.gamma
                gamma_right=self.gamma
                
            if self.boundary_left==0:
                b0=1.0
                c0=0.0
                d0=self.T_bound
            else:
                h_left=self.x[1]-self.x[0]
                coef_left=self.beta*dt/(h_left*h_left)
                b0=1.0+coef_left
                c0=-coef_left
                d0=(1.0-coef_left)*Temps_previous[0]+coef_left*Temps_previous[1]+dt*source[0] \
                    -dt*self.delta*((Temps_previous[0]+273)**4-(self.T_bound+273)**4) \
                    -dt*gamma_left*(Temps_previous[0]-self.T_bound)
                
            if self.boundary_right==0:
                a_last=0.0
                b_last=1.0
                d_last=self.T_bound
            else:
                h_right=self.x[-1]-self.x[-2]
                coef_right=self.beta*dt/(h_right*h_right)
                a_last=-coef_right
                b_last=1.0+coef_right
                d_last=(1.0-coef_right)*Temps_previous[-1]+coef_right*Temps_previous[-2]+dt*source[-1] \
                    -dt*self.delta*((Temps_previous[-1]+273)**4-(self.T_bound+273)**4) \
                    -dt*gamma_right*(Temps_previous[-1]-self.T_bound)
                
            Temps_previous = my_tridiagonal_solver(KSI_n_j,N_x,a,b,c,b0,c0,d0,a_last,b_last,d_last)
         # print(times1,times2)
        return Temps_previous
     

 
    
    def solve_Shrodinger(self,ERV,Tmtx=None):
        '''
        calculate eigenvalues and eigenvectors normalized by maximum. 
        return only  eigenvalues<0
        '''

        U=-2*self.k0**2*ERV*(1e-6)/self.r/self.refractive_index
        
        
        Vmtx=np.diag(U)
        if Tmtx is not None:
            Hmtx=Tmtx+Vmtx    
        else:
            Hmtx=self.Tmtx+Vmtx
        (eigvals,eigvecs)=la.eigh(Hmtx,check_finite=False)
        eigvecs=eigvecs.T
        
        indexes=np.where(eigvals<0)
        eigvals,eigvecs=eigvals[indexes],eigvecs[indexes]
        
        eigvecs=(eigvecs.T/(np.max(np.abs(eigvecs),axis=1))).T
        
        return eigvals,eigvecs
    
    def calculate_V_eff(self,x,psi_distrib,Seff):
        L_eff=integrate.trapezoid(psi_distrib**2,x)
        return L_eff*Seff
 
     
    def get_detunings_from_energies(self,E):
        wl = (-E/(2*self.k0**2))*self.lambda_0+self.lambda_0    
        return wl,LIGHT_SPEED*(1/wl-1/self.lambda_0)
    
    def calculate_deltas(self,x,psi_distrib):
        L_eff=integrate.trapezoid(abs(psi_distrib)**2,x)
        index=np.argmin(abs(x-self.taper_position))
        delta_c=psi_distrib[index]**2/L_eff*self.taper_C2
        delta_0=psi_distrib[index]**2/L_eff*(self.taper_ImD-self.taper_C2)+self.intristic_losses
        return delta_0,delta_c

    def solve_full_system(self,dt=1e-3,log=True):
        '''
        Полный расчёт динамики температуры (и резонансов).

        dt  - шаг по времени теплового решателя, в с.
        log - печатать ли прогресс расчёта.
        '''
        time1=time.time()
        T_array=np.zeros((np.size(self.times),np.size(self.x)),np.float32)
        T_array[0]=self.T
        N_steps=len(self.times)
        resonances_dynamics=[self.resonances]
      
        time_tic_1=0
        
        # ind1=np.argmin(abs(self.x_ERV[0]-self.x))-1
        # ind2=np.argmin(abs(self.x_ERV[-1]-self.x))+1
        
        for ii,t in enumerate(self.times[:-1]):
            source=np.zeros(len(self.x))
            
            if ii%100==0 and log:
                time_tic_2=time.time()
                time_remaining=(N_steps-ii)/100*(time_tic_2-time_tic_1)
                print('Modeling time={:.3f} s, step {} of {}, time remaining={:.0f} min {:.1f} s'.format(t,ii,N_steps,time_remaining//60,np.mod(time_remaining,60)))
                time_tic_1=time_tic_2
            
            
            if self.recalculating_modes:
                ERV=self.ERV_0+np.interp(self.x_ERV,self.x,self.T-self.T_bound)*self.thermal_optical_coefficient*self.r*1e6
                # ERV=self.ERV_0+(self.T[ind1:ind2]-self.T_bound)*self.thermal_optical_coefficient*self.r*1e6
                E_array,psi_distribs= self.solve_Shrodinger(ERV)
                resonance_wavelengths,delta_v=self.get_detunings_from_energies(E_array)
                resonances_dynamics.append(resonance_wavelengths)
                
            
            if self.laser_pumping:
                if self.follow_resonance is False:
                    laser_wavelength=self.pump_wavelengths[ii]
                    mode_to_pump=np.argmin(abs(laser_wavelength-resonance_wavelengths))
                    self.pump_detunings[ii]=laser_wavelength-resonance_wavelengths[mode_to_pump]
                else:
                    if len(resonance_wavelengths)<1:
                        print('ERROR: no resonances found')
                    mode_to_pump=self.mode_to_pump
                    laser_wavelength=resonance_wavelengths[mode_to_pump]+self.pump_detunings[ii]
                    self.pump_wavelengths[ii]=laser_wavelength
  
                Veff=self.calculate_V_eff(self.x_ERV,psi_distribs[mode_to_pump],self.Seff)
                resonance_wavelength=resonance_wavelengths[mode_to_pump]
                detuning_w=-2*np.pi*(laser_wavelength-resonance_wavelength)*LIGHT_SPEED/resonance_wavelength**2*1e6 # in 1/s
                
                
                if self.delta_0 is None:
                    delta_0,delta_c=self.calculate_deltas(self.x_ERV,psi_distribs[mode_to_pump])
                else:
                    delta_0=self.delta_0
                    delta_c=self.delta_c
                
                F=np.sqrt(4*self.pump_powers[ii]*delta_c/EPSILON_0/self.refractive_index**2/Veff)#
                Amplitude=np.sqrt(F**2/((delta_c+delta_0)**2+detuning_w**2)) 
                  
                intf= interp1d(self.x_ERV,psi_distribs,axis=1,bounds_error=False,fill_value=0)
                psi_distribs=intf(self.x)
                source=self.zeta*self.Seff*np.power(np.abs(Amplitude),2)*np.power(np.abs(psi_distribs[mode_to_pump]),2)
                
           
            # source[ind1:ind2]=self.zeta*self.Seff*np.power(np.abs(Amplitude),2)*np.power(np.abs(psi_distribs[mode_to_pump]),2)
            
                source[self.taper_position_index]+=self.taper_losses*self.pump_powers[ii]*self.theta/(self.x[self.taper_position_index]-self.x[self.taper_position_index-1])
            
            if self.CO2_powers is not None:
              source+=np.exp(-(2*(self.x-self.CO2_positions[ii])/self.CO2_spot_radius_z)**2)*self.CO2_powers[ii]*self.CO2_laser_effective_source
            
            if self.core_heating:
                inds=np.where((self.x>self.core_position)&(self.x<self.core_end_position))
                core_source=np.zeros(len(self.x))
                core_source[inds]=self.core_powers[ii]*self.core_splice_transmission*np.exp(-self.core_alpha*(self.x[inds]-self.core_position))
                source+=core_source*self.core_alpha*self.theta*self.core_ESA_parameter
                
            if self.secondary_pump_powers is not None:
                F_2=np.sqrt(4*self.secondary_pump_powers[ii]*delta_c/EPSILON_0/self.refractive_index**2/Veff)#
                Amplitude_2=np.sqrt(F**2/((delta_c+delta_0)**2+detuning_w**2)) 
                secondary_source=self.zeta*self.Seff*np.power(np.abs(Amplitude_2),2)*np.power(np.abs(psi_distribs[self.secondary_mode_to_pump]),2)
                source+=  secondary_source    
                
                
            # print(max(source))
            self.T=self.solve_temper_model_with_source(dt,self.times[ii+1]-self.times[ii],
                                                       np.asarray(self.T,dtype=np.float32),np.asarray(source,dtype=np.float32))
            T_array[ii+1]=self.T
            time_tic_2=time.time()
        if self.laser_pumping:
            self.pump_wavelengths[-1]=laser_wavelength
        self.T_dynamics=T_array
        self.resonances_dynamics=resonances_dynamics
        time2=time.time()
        time_elapsed=time2-time1
        print('Total time of calculation is {} min {:.0f} s'.format(time_elapsed//60, np.mod(time_elapsed,60)))
        return T_array,resonances_dynamics
    
  
        
        
    def get_ERV_at_T(self,T=0, mode_resolution_x=None):
        if len(T)<1:
            ERV=self.ERV_0
        else:
            ERV=self.ERV_0+np.interp(self.x_ERV,self.x,T-self.T_bound)*self.thermal_optical_coefficient*self.r*1e6
        return ERV
  
    def get_modes_at_T(self,T=0, mode_resolution_x=None):
        ERV=self.get_ERV_at_T(T, mode_resolution_x)
        if mode_resolution_x!=None:
            dense_x=np.arange(self.x_ERV[0],self.x_ERV[-1],mode_resolution_x)
            ERV=np.interp(dense_x,self.x_ERV,ERV)
            dx=dense_x[1]-dense_x[0]
            N=np.size(dense_x)-1
            Tmtx=-1/dx**2*sparse.diags([-2*np.ones(N+1),np.ones(N+1)[1:],np.ones(N+1)[1:]],[0,-1,1]).toarray()
        else:
            Tmtx=None
        
        E,psi_distribs=self.solve_Shrodinger(ERV,Tmtx)
        resonance_wavelengths,_=self.get_detunings_from_energies(E)

        return resonance_wavelengths,(dense_x,psi_distribs)
        
    def get_modes_dynamics(self):
        resonances=[]
        for ii,T in enumerate(self.T_dynamics):
            resonance_wavelengths=self.get_resonances_at_T(T)
            resonances.append(resonance_wavelengths)
        self.resonances_dynamics=resonances
        return resonances

    def get_transmission(self, resonance_dynamics, pump_wavelengths):
        detuning_w=-2*np.pi*(pump_wavelengths-resonance_dynamics)*LIGHT_SPEED/self.lambda_0**2*1e6 # in 1/s
        transmission=1-4*self.delta_0*self.delta_c/((self.delta_0+self.delta_c)**2+detuning_w**2)
        return transmission
    
    
    def get_amplitude(self, resonance_dynamics, pump_wavelengths,normalized=True):
        '''
        amplitude calculated for the linear stationary case
        if "normalized" - normalized to the maximum of the amplitude
        '''
        
        detuning_w=-2*np.pi*(pump_wavelengths-resonance_dynamics)*LIGHT_SPEED/self.lambda_0**2*1e6 # in 1/s
        if self.delta_0 is None:
            delta_0,delta_c=self.calculate_deltas(self.x_ERV,self.psi_distribs[self.mode_to_pump])
        if normalized:
            a_2=(self.delta_0+self.delta_c)**2/((self.delta_0+self.delta_c)**2+detuning_w**2)
        else:
            Veff=self.calculate_V_eff(self.x_ERV,self.psi_distribs[self.mode_to_pump],self.Seff)
            F=np.sqrt(4*self.pump_powers*self.delta_c/EPSILON_0/self.refractive_index**2/Veff)#
            a_2=(F**2/((self.delta_c+self.delta_0)**2+detuning_w**2)) 
      
        return a_2
        
    def plot_pump_dynamics(self):
        plt.figure()
        plt.plot(self.times,self.pump_wavelengths)
        plt.xlabel('Time, s')
        plt.ylabel('Wavelength, nm')
        plt.twinx(plt.gca())
        plt.plot(self.times,self.pump_powers,color='red')
        plt.ylabel('Power, W')
        plt.tight_layout()
        
    
    def plot_modes_distribs(self):
        _,psi_distribs=self.solve_Shrodinger(self.ERV_0)
        plt.figure()
        plt.plot(self.x_ERV, self.ERV_0,color='black')
        plt.xlabel('Position, mm')
        plt.ylabel('ERV, nm')
        plt.twinx(plt.gca())
        # plt.plot(x_ERV,psi_distribs[5]**2)
        for psi in psi_distribs:
            plt.plot(self.x_ERV,abs(psi)**2)
        plt.ylabel('Intensity')
    
    def plot_modes_dynamics(self,xaxis='waves',step=20,modes_to_plot=None):
        import matplotlib.cm as cm
        if modes_to_plot is None:
            n = max([len(i) for i in self.resonances_dynamics])
        else:
            n=len(modes_to_plot)
        colormap = cm.rainbow(np.linspace(0, 1, n))
        plt.figure()
        
        for ii,T in enumerate(self.times):
            if ii%step==0:
                color_index=0
                for jj,w in enumerate(self.resonances_dynamics[ii]):
                    # print(w)
                    if modes_to_plot is not None:
                        if jj not in modes_to_plot:
                            continue
                    if xaxis=='waves':
                        plt.scatter(self.pump_wavelengths[ii], w,color=colormap[color_index])
                        
                    elif xaxis=='times':
                        plt.scatter(T, w,color=colormap[color_index])
                    color_index=+1
                        
                           
        if xaxis=='waves':
            plt.xlabel('Pump wavelength, nm')
        elif xaxis=='times':
            plt.xlabel('Time, s')
            
        plt.ylabel('Resonance wavelength, nm')
        if xaxis=='times':
            plt.plot(self.times, self.pump_wavelengths)
   
            
    def plot_T_dynamics(self,step=1):
        fig, ax = plt.subplots()
        plt.xlabel('Coordinate, mm')
        plt.ylabel('Temperature, C')
        T_max=np.max(self.T_dynamics)
        def update(frame):
            ax.clear()
            ax.plot(self.x, self.T_dynamics[frame])
            ax.set_ylim(self.T_bound, T_max)
            ax.set_title(f'Time: {self.times[frame]:.2f} s')
            
            
        ani = FuncAnimation(fig, update, frames=len(self.T_dynamics[::step]), repeat=False)
        
        # Save as GIF
        ani.save("Results.gif", writer=PillowWriter(fps=10))
        plt.show()
        
        
    def plot_T_max_dynamics(self):
        plt.figure()
        T_max=np.max(self.T_dynamics,axis=1)
        plt.plot(self.times, T_max)
        
        plt.xlabel('Time,s')
        plt.ylabel('Temperature at maximum, C')
        
    def plot_T(self,time):
        time_ind=np.argmin(abs(self.times-time))
        plt.figure()
        plt.plot(self.x, self.T_dynamics[time_ind])
        plt.xlabel('Position, mm')
        plt.ylabel('Temperature, C')

    def save_model(self,f_name):
        temp=self.medium
        with open(f_name,'wb') as f:
            self.medium=None
            pickle.dump(self,f)
            self.medium=temp
            
    def load_results(self,f_name):
        with open(f_name,'rb') as f:
            [self.x,self.times, self.ERV_0,self.pump_powers,self.pump_wavelengths,self.T_dynamics,self.resonances_dynamics]=pickle.load(f)
            
            
def load_model(f_name):
    with open(f_name,'rb') as f:
        model=pickle.load(f)
    return model
        
            
    
    
def get_FSR(resonances,number_of_modes=None):
    if number_of_modes==None:
        number_of_modes=len(resonances)
    freqs=LIGHT_SPEED/1e3/resonances[:number_of_modes] # in GHz
    diff=np.diff(freqs)
    return diff
    
    
def get_Dint(resonances,pump_mode,number_of_modes=None):
    if number_of_modes==None:
        number_of_modes=len(resonances)
    freqs=LIGHT_SPEED/1e3/resonances[:number_of_modes] # in GHz
    diff=np.diff(freqs)
    FSR=(diff[pump_mode]+diff[pump_mode-1])/2
    linspace=np.arange(0,number_of_modes)-pump_mode
    mu_by_FSR=(linspace)*(np.ones(np.shape(freqs)).T*FSR).T
    Dint=freqs-mu_by_FSR-freqs[pump_mode]
    return Dint




def get_synchronism(resonances,pump_mode,number_of_modes=None):
    if number_of_modes==None:
        number_of_modes=len(resonances)
    freqs=LIGHT_SPEED/1e3/resonances # in GHz
    S=[]
    for ii in range(number_of_modes):
        S.append(freqs[pump_mode+ii]+freqs[pump_mode-ii]-2*freqs[pump_mode])
    return np.array(S)



def get_Dint_dynamics(resonances_dynamics,mode_to_pump,number_of_modes):
    Dint_array=[]
    for resonances in resonances_dynamics:
        Dint=get_Dint(resonances,mode_to_pump,number_of_modes)
        Dint_array.append(Dint)
        
    return Dint_array    

def plot_Dint_dynamics(resonances_dynamics,mode_to_pump,number_of_modes):
    Dint_array=get_Dint_dynamics(resonances_dynamics, mode_to_pump, number_of_modes)
    plt.figure()
    plt.plot(Dint_array[0],label='init')
    plt.plot(Dint_array[-1],label='final')
    plt.legend()
    plt.xlabel('Mode number')
    plt.ylabel(r'$D_{int}$, GHz')
    plt.tight_layout()
    
    D_added=Dint_array[-1]-Dint_array[0]
    plt.figure()
    plt.plot(D_added)
    plt.xlabel('Mode number')
    plt.ylabel(r'$D_{int}^{thermal}$, GHz')
    plt.tight_layout()
         

           


    
if __name__=='__main__':
    print()
    # a=SNAP_ThermalModel(0,0,0)
    
    
