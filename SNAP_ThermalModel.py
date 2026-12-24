# -*- coding: utf-8 -*-
"""
Created on Tue Apr 11 16:47:39 2023

@author: Илья
"""


__date__='2026.12.24'
__version__='2.1'
# 2.1: convective losses with h(T) of still air (heat_exchange_air) by default instead of the constant 10 W/m^2/K;
#      parameter heat_exchange of SNAP_ThermalModel ('air', 'constant', number or function of T)
# 2.0: capillary (r_in>0): heat sources are divided by the wall area pi*(r_out**2-r_in**2) (was pi*r_out**2);
#      ERV after relaxation scales with the radius (swelling from the density change), not with the area;
#      estimate_ERV_through_relaxation(ERV_max, swelling)
# 1.9: set_SNAP_parameters takes refractive_index (default - from the material) and mode_depth;
#      get_modes_at_T and get_modes_dynamics fixed; numba is optional

import numpy as np
try:
    from numba import njit
except ImportError: # numba is optional: it only speeds up my_tridiagonal_solver (not used by the main solver)
    def njit(*args,**kwargs):
        if len(args)==1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f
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
SIGMA_SB=5.670374e-8*1e-6 #W/mm**2/K**4 Stefan-Boltzmann constant
SIGMA=0.92*SIGMA_SB # kept for backward compatibility; emissivity is now a parameter (see SNAP_ThermalModel.__init__)
LASER_INITIAL_SPOT_RADIUS=3.5/2


def heat_exchange_air(T,diameter,T_bound=20):
    '''
    Heat exchange coefficient h (W/mm**2/K) of a horizontal cylinder in still air: natural convection and
    heat conduction of the air, without radiation.
    Churchill & Chu, Int. J. Heat Mass Transfer 18, 1049 (1975), laminar + turbulent, Ra=1e-5..1e12:
        Nu = (0.60 + 0.387*Ra**(1/6)/(1+(0.559/Pr)**(9/16))**(8/27))**2,  h = Nu*k_air/diameter
    Properties of the air at 1 atm are taken at the mean of the surface and ambient temperatures.
    For a 125 um fiber Nu~0.4-0.5, i.e. h=115 W/m^2/K at 50 C and 270 W/m^2/K at 1400 C.
    The formula is for a long uniformly heated cylinder in steady state; for a hot zone shorter than ~1 mm
    the real h may be higher. An air flow also increases h.

    T, T_bound - surface and ambient temperatures, C; diameter - outer diameter, mm.
    '''
    dT=np.maximum(np.abs(np.asarray(T,dtype=np.float64)-T_bound),0.1)
    T_film=(np.asarray(T,dtype=np.float64)+T_bound)/2+273.15 # K
    D=diameter*1e-3 # m
    k_air=0.0263*(T_film/300)**0.8 # W/m/K
    viscosity=1.716e-5*(T_film/273.15)**1.5*(273.15+110.4)/(T_film+110.4) # Pa*s, Sutherland
    nu=viscosity/(1.177*300/T_film) # m^2/s
    Pr=0.70
    Ra=9.81/T_film*dT*D**3/nu**2*Pr
    Nu=(0.60+0.387*Ra**(1/6)/(1+(0.559/Pr)**(9/16))**(8/27))**2
    return Nu*k_air/D*1e-6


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

def make_graded_grids(x_min,x_max,x_ERV_init,ERV_0_init,mode_resolution_x,max_step=0.2,growth=1.05):
    '''
    Same as make_uneven_grids, but outside the ERV region the thermal grid is not uniform:
    the step grows geometrically (by factor "growth" per node) from mode_resolution_x up to max_step.
    Far from the heated region the temperature is smooth, so a coarse step there does not
    change the result, while the number of nodes (and the calculation time) drops many times.

    mode_resolution_x - step inside the ERV region (the same as for the modes), mm
    max_step          - maximal step of the thermal grid far from the ERV region, mm
    growth            - ratio of neighbouring steps (1.02..1.1 is safe for the 2nd order scheme)
    '''
    x_ERV=np.arange(min(x_ERV_init)-0.3,max(x_ERV_init)+0.3,mode_resolution_x)
    ERV_0=np.interp(x_ERV, x_ERV_init, ERV_0_init)

    def side(start,end,direction):
        pts=[]
        h=mode_resolution_x
        p=start
        while True:
            h=min(h*growth,max_step)
            p=p+direction*h
            if direction*(end-p)<=0.5*h: # do not leave a tiny last cell
                pts.append(end)
                break
            pts.append(p)
        return np.array(pts)

    left=side(x_ERV[0],x_min,-1)[::-1] if x_min<x_ERV[0] else np.array([])
    right=side(x_ERV[-1],x_max,+1) if x_max>x_ERV[-1] else np.array([])
    x=np.concatenate((left,x_ERV,right))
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
                 boundary_right='dirichlet',
                 emissivity=None,
                 temperature_dependent_properties=True,
                 heat_exchange='air'):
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
        emissivity      - коэффициент серости поверхности для радиационных потерь: число или функция T (в °C).
                          Если None, берётся medium.emissivity (если его нет в файле материала, 0.92).
        temperature_dependent_properties - учитывать зависимость теплоёмкости и теплопроводности от
                          температуры, если в файле материала есть функции specific_heat_capacity_T(T) и
                          thermal_conductivity_T(T) (T в °C). Иначе используются постоянные значения.
        heat_exchange   - коэффициент теплоотдачи с поверхности h (без излучения), в Вт/(мм**2*К):
                          'air' (по умолчанию) - h(T) неподвижного воздуха для цилиндра диаметром 2*r_out,
                                       см. heat_exchange_air (для волокна 125 мкм 115..270 Вт/м**2/К);
                          'constant' - постоянное medium.heat_exchange из файла материала (как до версии 2.1);
                          число      - постоянное значение;
                          функция T (T в °C).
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
        # convective losses: dT/dt=-gamma*(T-T_bound), gamma=h*gamma_per_h
        self.gamma_per_h=1/self.medium.specific_heat_capacity/self.medium.density*2*r_out/(r_out**2-r_in**2)
        self.set_heat_exchange(heat_exchange)
        if emissivity is None:
            emissivity=getattr(self.medium,'emissivity',0.92)
        self.emissivity=emissivity
        # radiative losses coefficient without emissivity; delta=delta_black*emissivity
        self.delta_black=SIGMA_SB/self.medium.specific_heat_capacity/self.medium.density*2*r_out/(r_out**2-r_in**2)
        self.delta=self.delta_black*emissivity if not callable(emissivity) else None

        self.temperature_dependent_properties=bool(temperature_dependent_properties) and \
            hasattr(self.medium,'specific_heat_capacity_T') and hasattr(self.medium,'thermal_conductivity_T')
            
        if absorption is None: # if no absorption specified, take the volumetric absorption of the material
            modal_heat_const=EPSILON_0*self.medium.refractive_index*LIGHT_SPEED*self.medium.absorption/2
        else:
            modal_heat_const=EPSILON_0*self.medium.refractive_index*LIGHT_SPEED*absorption/2
        # note that zeta should be muplyplied by Seff, depending on specific mode
        self.area=np.pi*(r_out**2-r_in**2) # mm^2, cross-section of the glass (wall of a capillary)
        self.zeta=modal_heat_const/self.medium.density/self.medium.specific_heat_capacity/self.area # without Seff!
        self.theta=1/(self.medium.specific_heat_capacity*self.area*self.medium.density) # power per length -> heating rate
        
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
        
        
        
    
    
    def set_heat_exchange(self,heat_exchange):
        '''
        heat_exchange - 'air', 'constant', число (Вт/(мм**2*К)) или функция T (в °C), см. __init__.
        '''
        self._gamma_table=None
        if heat_exchange is None or (isinstance(heat_exchange,str) and heat_exchange=='constant'):
            heat_exchange=self.medium.heat_exchange
        self.heat_exchange=heat_exchange # number, 'air' or function
        if isinstance(heat_exchange,str) and heat_exchange!='air':
            raise ValueError("heat_exchange should be 'air', 'constant', a number or a function of T")
        if isinstance(heat_exchange,str) or callable(heat_exchange):
            # table with 1 K step, so that a function of T is evaluated only once
            T_tab=np.arange(-100.0,5001.0,1.0)
            h_tab=heat_exchange(T_tab) if callable(heat_exchange) else heat_exchange_air(T_tab,2*self.r,self.T_bound)
            self._gamma_table=np.broadcast_to(np.asarray(h_tab,dtype=np.float64),T_tab.shape)*self.gamma_per_h
            self.gamma=float(np.interp(self.T_bound,T_tab,self._gamma_table)) # value at T_bound, not used by the solver
        else:
            self.gamma=heat_exchange*self.gamma_per_h

    def _convection_rate(self,T):
        '''gamma (1/s) at the nodes with temperatures T: constant or from the table of h(T); cooled ends are constant'''
        table=getattr(self,'_gamma_table',None) # None also for the models saved by older versions
        if table is None:
            return self.gamma_array if self.active_cooling else self.gamma
        u=np.clip(T+100.0,0.0,len(table)-1.000001)
        i=u.astype(np.intp)
        gamma=table[i]+(u-i)*(table[i+1]-table[i])
        if self.active_cooling:
            index=self.active_cooling_index
            gamma[:index]=self.gamma_array[0]
            gamma[-index:]=self.gamma_array[-1]
        return gamma

    def set_active_cooling(self,active_heat_exchange,active_cooling_length):
        '''
        active_heat_exchange  - коэффициент теплообмена на охлаждаемых участках, в Вт/(мм**2*К).
        active_cooling_length - длина охлаждаемого участка с КАЖДОГО конца волокна, в мм
                                (суммарно охлаждается 2*active_cooling_length).
        '''
        self.active_cooling=True
        index=np.argmin(abs(self.x-(self.x[0]+active_cooling_length)))
        self.gamma_array=np.ones(len(self.x))*self.gamma
        self.active_cooling_index=index
        self.gamma_array[0:index]=self.gamma_per_h*active_heat_exchange
        self.gamma_array[-index:]=self.gamma_per_h*active_heat_exchange
  
    
    # @njit(parallel=True)
    def get_ERV_max(self,swelling='uniform'):
        '''
        ERV (nm) after complete relaxation of the glass.
        Mechanism: relaxation changes the density of the glass, the excess volume makes the fiber swell.
        The relative change of the cross-section area eps is a property of the glass, so for a solid fiber
        dr = eps*pi*r**2/(2*pi*r) = eps*r/2, i.e. ERV_max is proportional to the radius:
            ERV_max = medium.ERV_relaxation_per_mm_of_radius * r_out
        (calibration: 10.6 nm for r_out=62.5 mkm). The change of the refractive index with the density
        is also proportional to eps and is included in the calibration.
        Capillary (r_in>0):
          swelling='uniform'  - the heated wall swells uniformly in the cross-section plane: all radii
                                grow by the same factor, the result is the same as for a solid fiber of r_out;
          swelling='outward'  - the inner radius stays, all the excess area goes outward:
                                dr_out = eps*(r_out**2-r_in**2)/(2*r_out), ERV_max is smaller by
                                (1-(r_in/r_out)**2) (the index change is assumed to scale the same way).
        The real case for a thin wall is probably between the two.
        '''
        if hasattr(self.medium,'ERV_relaxation_per_mm_of_radius'):
            ERV_max=self.medium.ERV_relaxation_per_mm_of_radius*self.r
        else: # old material files: ERV_max proportional to the area
            ERV_max=self.medium.maximum_ERV_per_square_mm*np.pi*self.r**2
        if swelling=='uniform':
            return ERV_max
        elif swelling=='outward':
            return ERV_max*(1-(self.r_in/self.r)**2)
        raise ValueError("swelling should be 'uniform' or 'outward'")

    def estimate_ERV_through_relaxation(self,ERV_max=None,swelling='uniform'):
        '''
        estimating ERV appearing during the whole process of heating
        ERV_max  - ERV (nm) after complete relaxation; None - get_ERV_max(swelling)
        swelling - 'uniform' or 'outward', for a capillary, see get_ERV_max
       
        Vectorized version: relaxation is computed only for the nodes that ever were hotter
        than T_annealing-200 (elsewhere ERV stays zero), and at once for all time steps:
        DefectsStrength(t_k) = exp( -sum_{i<=k} dt_i/t_relaxation(T_i) ).
        '''
        T_threshold = self.medium.T_annealing - 200
        ERV_dynamics = np.zeros((len(self.times), len(self.x)), dtype=np.float32)
        final_ERV = np.zeros(len(self.x), dtype=np.float32)
        if len(self.times) < 2:
            return final_ERV, ERV_dynamics

        T_dyn = self.T_dynamics[1:]  # step ii uses T at ii+1 and dt=times[ii+1]-times[ii]
        hot = np.nonzero(T_dyn.max(axis=0) > T_threshold)[0]
        if hot.size == 0:
            return final_ERV, ERV_dynamics

        T_hot = np.asarray(T_dyn[:, hot], dtype=np.float64)
        dt_all = np.diff(self.times)[:, None]
        with np.errstate(over='ignore', divide='ignore'):
            t_relaxation = self.medium.viscosity(T_hot) / self.medium.Young_modulus
            log_strength = np.where(T_hot > T_threshold, -dt_all / t_relaxation, 0.0)
        DefectsStrength = np.exp(np.cumsum(log_strength, axis=0))

        if ERV_max is None:
            ERV_max = self.get_ERV_max(swelling)
        ERV_dynamics[1:, hot] = (1.0 - DefectsStrength) * ERV_max
        final_ERV[hot] = ERV_dynamics[-1, hot]
        return final_ERV, ERV_dynamics


  
    def set_SNAP_parameters(self,x_ERV:np.array,ERV_0:np.array,intristic_losses,lambda_0,refractive_index=None,mode_depth=2e-3):
        '''
        x_ERV            - плотная сетка (по x) для определения ERV (эффективной вариации радиуса), в мм.
        ERV_0            - начальный профиль ERV (до нагрева), в нм.
        intristic_losses - собственные потери резонатора, в 1/с.
        lambda_0         - рабочая длина волны, в нм.
        refractive_index - показатель преломления для расчёта мод и поля в моде.
                           Если None, берётся refractive_index материала из media_params.
        mode_depth       - эффективная радиальная глубина моды у поверхности, в мм
                           (эффективная площадь сечения моды Seff=2*pi*r_out*mode_depth).
        '''
        self.x_ERV=x_ERV
        self.ERV_0=ERV_0
        self.intristic_losses=intristic_losses # in 1/s
        
        dx=self.x_ERV[1]-self.x_ERV[0]
        N=np.size(self.x_ERV)
        # kinetic operator -d2/dx2 is tridiagonal: keep only its diagonals (dense matrix is built on demand, see Tmtx)
        self._T_diag=np.full(N,2/dx**2)
        self._T_offdiag=np.full(N-1,-1/dx**2)
        self.__dict__.pop('Tmtx',None)

        if refractive_index is None:
            refractive_index=self.medium.refractive_index
        self.refractive_index=refractive_index
        self.k0=2*np.pi*self.refractive_index/(lambda_0*1e-6) # in 1/mm
        
        self.mode_depth=mode_depth # mm
        self.Seff=mode_depth*2*np.pi*self.r 
        self.lambda_0=lambda_0
        
        
        E,psi_distribs=self.solve_Shrodinger(ERV_0)
        
        self.resonances,self.delta_v=self.get_detunings_from_energies(E)
        
        self.psi_distribs=psi_distribs


        
    def set_external_CO2_laser_parameters(self,times,powers, positions,spot_radius_y,shift_y,spot_radius_z,absorbed_fraction=None):
        '''
        times          - моменты времени, в с.
        powers         - мощность CO2-лазера, в Вт.
        positions      - положение лазера вдоль оси волокна, в мм.
        spot_radius_y  - радиус пятна лазера в поперечном (перпендикулярном цилиндру) направлении, в мм.
        shift_y        - сдвиг луча поперёк цилиндра, в мм.
        spot_radius_z  - радиус пятна лазера вдоль оси волокна, в мм.
        Радиусы пятна - по уровню 1/e^2 интенсивности: I ~ exp(-2*(z/spot_radius_z)**2).
        absorbed_fraction - доля попавшей на волокно мощности, которая поглощается (остальное отражается).
                         Если None, берётся medium.CO2_absorbed_fraction (если его нет в файле материала, 1).
        '''
        if absorbed_fraction is None:
            absorbed_fraction=getattr(self.medium,'CO2_absorbed_fraction',1.0)
        self.CO2_absorbed_fraction=absorbed_fraction
        if self.times is None:
            self.times=times
        elif len(self.times)!=len(powers):
            print('error! Times already are set with different array size')
            return
        self.CO2_positions=positions # in mm
        self.CO2_powers=powers # in W
        self.CO2_spot_radius_z=spot_radius_z
        # fraction of the beam within |y-shift_y|<r is 0.5*(erf(..)-erf(..)); 1/integral of exp(-2(z/w)^2) is 2/(sqrt(2pi)*w)
        self.CO2_laser_effective_source=absorbed_fraction*self.theta/np.sqrt(2*np.pi)/self.CO2_spot_radius_z*(erf((shift_y+self.r)*np.sqrt(2)/spot_radius_y)-erf((shift_y-self.r)*np.sqrt(2)/spot_radius_y))
        
        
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
        
        
    
    def _get_CN_operator(self,dt):
        '''
        Crank-Nicolson operators for time step dt (cached: they depend only on dt and the grid).
        Second-order three-point approximation of d2T/dx2 on an uneven grid:
            2/(h_a+h_b) * [ (T_{j+1}-T_j)/h_a - (T_j-T_{j-1})/h_b ]
        (for an even grid it coincides with the previous scheme).
        The implicit tridiagonal matrix is LU-factorized once (LAPACK dgttrf),
        then every time step costs one dgttrs call.
        '''
        key=(float(dt),self.N_x,self.boundary_left,self.boundary_right,float(self.beta))
        cache=getattr(self,'_CN_cache',None)
        if cache is not None and cache[0]==key:
            return cache[1]
        from scipy.linalg import lapack
        x=np.asarray(self.x,dtype=np.float64)
        N=self.N_x
        h_a=x[2:]-x[1:-1] # x[j+1]-x[j]
        h_b=x[1:-1]-x[:-2] # x[j]-x[j-1]
        r=self.beta*dt
        k_up=2*r/(h_a*(h_a+h_b))   # coefficient at T_{j+1}
        k_lo=2*r/(h_b*(h_a+h_b))   # coefficient at T_{j-1}
        k_c=2*r/(h_a*h_b)          # = k_up+k_lo

        # implicit matrix: lower (dl), main (d), upper (du) diagonals
        d=np.ones(N); du=np.zeros(N-1); dl=np.zeros(N-1)
        d[1:-1]=1+0.5*k_c; du[1:]=-0.5*k_up; dl[:-1]=-0.5*k_lo
        # explicit operator
        e_d=np.zeros(N); e_up=np.zeros(N-1); e_lo=np.zeros(N-1)
        e_d[1:-1]=1-0.5*k_c; e_up[1:]=0.5*k_up; e_lo[:-1]=0.5*k_lo

        if self.boundary_left==1:
            h_left=x[1]-x[0]
            coef_left=r/(h_left*h_left)
            d[0]=1.0+coef_left; du[0]=-coef_left
            e_d[0]=1.0-coef_left; e_up[0]=coef_left
        if self.boundary_right==1:
            h_right=x[-1]-x[-2]
            coef_right=r/(h_right*h_right)
            d[-1]=1.0+coef_right; dl[-1]=-coef_right
            e_d[-1]=1.0-coef_right; e_lo[-1]=coef_right

        dl_f,d_f,du_f,du2_f,ipiv,info=lapack.dgttrf(dl,d,du)
        if info!=0:
            raise np.linalg.LinAlgError('dgttrf failed, info={}'.format(info))
        op=dict(lu=(dl_f,d_f,du_f,du2_f,ipiv),e_d=e_d,e_up=e_up,e_lo=e_lo)
        self._CN_cache=(key,op)
        return op

    def solve_temper_model_with_source(self,dt:float,t_max:float,T:np.array,source:np.array):
        '''
        Integrates the heat equation over the interval t_max with the (constant) source,
        using an integer number of Crank-Nicolson steps: n=round(t_max/dt), step=t_max/n.
        (Previously steps of dt were made "while t<t_max", which, due to rounding of floats,
        sometimes made one extra step, i.e. integrated longer than t_max.)

        made by Arkady
        refactored by Ilya
        '''
        n_steps=max(1,int(round(t_max/dt)))
        dt=t_max/n_steps
        if self.temperature_dependent_properties or callable(self.emissivity):
            return self._solve_temper_variable_properties(dt,n_steps,T,source)
        op=self._get_CN_operator(dt)
        dl_f,d_f,du_f,du2_f,ipiv=op['lu']
        e_d,e_up,e_lo=op['e_d'],op['e_up'],op['e_lo']
        from scipy.linalg.lapack import dgttrs

        T=np.array(T,dtype=np.float64)
        source=np.asarray(source,dtype=np.float64)
        T_b=float(self.T_bound)
        T_b4=(T_b+273.0)**4
        delta=self.delta_black*self.emissivity
        dirichlet_left=self.boundary_left==0
        dirichlet_right=self.boundary_right==0

        for _ in range(n_steps):
            # explicit part: (1 - A/2) T + dt*(source - radiation - convection)
            rad=T+273.0
            rad*=rad
            rad*=rad
            rad-=T_b4
            rhs=source-delta*rad-self._convection_rate(T)*(T-T_b)
            rhs*=dt
            rhs+=e_d*T
            rhs[:-1]+=e_up*T[1:]
            rhs[1:]+=e_lo*T[:-1]
            if dirichlet_left:
                rhs[0]=T_b
            if dirichlet_right:
                rhs[-1]=T_b
            T,info=dgttrs(dl_f,d_f,du_f,du2_f,ipiv,rhs)
        return T

    def _lookup_properties(self,T):
        '''
        Cp0/Cp(T) and k(T)/k0, linearly interpolated from tables with 1 K step
        (much faster than evaluating the material functions at every node and step)
        '''
        tables=getattr(self,'_property_tables',None)
        if tables is None:
            T_tab=np.arange(-100.0,5001.0,1.0)
            s_tab=self.medium.specific_heat_capacity/self.medium.specific_heat_capacity_T(T_tab)
            k_tab=self.medium.thermal_conductivity_T(T_tab)/self.medium.thermal_conductivity
            tables=(T_tab[0],s_tab,k_tab)
            self._property_tables=tables
        T_0,s_tab,k_tab=tables
        u=np.clip(T-T_0,0.0,len(s_tab)-1.000001)
        i=u.astype(np.intp)
        w=u-i
        s=s_tab[i]+w*(s_tab[i+1]-s_tab[i])
        kappa=k_tab[i]+w*(k_tab[i+1]-k_tab[i])
        return s,kappa

    def _solve_temper_variable_properties(self,dt,n_steps,T,source):
        '''
        Crank-Nicolson steps for  rho*Cp(T) dT/dt = d/dx( k(T) dT/dx ) + Q - losses,
        with Cp(T), k(T) and emissivity(T) taken at the beginning of each step (lagged coefficients,
        error O(dt)). Conservative scheme: k at the half-nodes is the mean of the neighbouring nodes.
        All the constants of the model (beta, gamma, delta, theta, zeta) are defined with the
        room-temperature Cp and k, so here they are rescaled by Cp0/Cp(T) and k(T)/k0.
        '''
        from scipy.linalg import lapack
        x=np.asarray(self.x,dtype=np.float64)
        N=self.N_x
        h_a=x[2:]-x[1:-1]
        h_b=x[1:-1]-x[:-2]
        h_sum=h_a+h_b
        h_left=x[1]-x[0]
        h_right=x[-1]-x[-2]

        r=self.beta*dt
        T=np.array(T,dtype=np.float64)
        source=np.asarray(source,dtype=np.float64)
        T_b=float(self.T_bound)
        T_b4=(T_b+273.0)**4
        neumann_left=self.boundary_left==1
        neumann_right=self.boundary_right==1

        d=np.empty(N); du=np.zeros(N-1); dl=np.zeros(N-1)
        e_d=np.empty(N); e_up=np.zeros(N-1); e_lo=np.zeros(N-1)

        for _ in range(n_steps):
            if self.temperature_dependent_properties:
                s,kappa=self._lookup_properties(T)  # Cp0/Cp(T) and k(T)/k0 at the nodes
                k_half=0.5*(kappa[1:]+kappa[:-1])   # k at x_{j+1/2}
            else:
                s=np.ones(N)
                k_half=np.ones(N-1)
            if callable(self.emissivity):
                delta=self.delta_black*self.emissivity(T)
            else:
                delta=self.delta_black*self.emissivity

            k_up=2*r*s[1:-1]*k_half[1:]/(h_a*h_sum)
            k_lo=2*r*s[1:-1]*k_half[:-1]/(h_b*h_sum)
            k_c=k_up+k_lo
            d[1:-1]=1+0.5*k_c; du[1:]=-0.5*k_up; dl[:-1]=-0.5*k_lo
            e_d[1:-1]=1-0.5*k_c; e_up[1:]=0.5*k_up; e_lo[:-1]=0.5*k_lo
            if neumann_left:
                coef=r*s[0]*k_half[0]/(h_left*h_left)
                d[0]=1.0+coef; du[0]=-coef; e_d[0]=1.0-coef; e_up[0]=coef
            else:
                d[0]=1.0; du[0]=0.0; e_d[0]=0.0; e_up[0]=0.0
            if neumann_right:
                coef=r*s[-1]*k_half[-1]/(h_right*h_right)
                d[-1]=1.0+coef; dl[-1]=-coef; e_d[-1]=1.0-coef; e_lo[-1]=coef
            else:
                d[-1]=1.0; dl[-1]=0.0; e_d[-1]=0.0; e_lo[-1]=0.0

            rad=T+273.0
            rad*=rad
            rad*=rad
            rad-=T_b4
            rhs=s*(source-delta*rad-self._convection_rate(T)*(T-T_b))
            rhs*=dt
            rhs+=e_d*T
            rhs[:-1]+=e_up*T[1:]
            rhs[1:]+=e_lo*T[:-1]
            if not neumann_left:
                rhs[0]=T_b
            if not neumann_right:
                rhs[-1]=T_b
            _,_,_,T,info=lapack.dgtsv(dl,d,du,rhs)
            if info!=0:
                raise np.linalg.LinAlgError('dgtsv failed, info={}'.format(info))
        return T

    # @jit(nopython=False)
    def solve_temper_model_with_source_old(self,dt:float,t_max:float,T:np.array,source:np.array):

        '''
        previous version (kept for comparison); only a constant heat exchange coefficient (heat_exchange='constant')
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
     

 
    
    @property
    def Tmtx(self):
        '''dense kinetic matrix -d2/dx2 on x_ERV (kept for backward compatibility)'''
        if '_T_diag' not in self.__dict__: # model pickled by an older version
            return self.__dict__.get('Tmtx')
        return np.diag(self._T_diag)+np.diag(self._T_offdiag,1)+np.diag(self._T_offdiag,-1)

    @Tmtx.setter
    def Tmtx(self,value):
        value=np.asarray(value)
        self._T_diag=np.diag(value).copy()
        self._T_offdiag=np.diag(value,1).copy()

    def _kinetic_diagonals(self,Tmtx=None):
        if Tmtx is not None:
            return np.diag(Tmtx).copy(),np.diag(Tmtx,1).copy()
        if '_T_diag' in self.__dict__:
            return self._T_diag,self._T_offdiag
        T_old=self.__dict__['Tmtx'] # model pickled by an older version
        return np.diag(T_old).copy(),np.diag(T_old,1).copy()

    def solve_Shrodinger(self,ERV,Tmtx=None):
        '''
        calculate eigenvalues and eigenvectors normalized by maximum.
        return only  eigenvalues<0

        The Hamiltonian is tridiagonal, so a tridiagonal eigensolver is used and only
        eigenpairs with eigenvalues<0 are computed: O(N*N_modes) instead of O(N^3) for dense eigh.
        '''

        U=-2*self.k0**2*np.asarray(ERV,dtype=np.float64)*(1e-6)/self.r/self.refractive_index
        T_diag,T_offdiag=self._kinetic_diagonals(Tmtx)
        d=T_diag+U
        N=len(d)
        if N<2:
            eigvals=d.copy()
            eigvecs=np.ones((N,N))
        else:
            # Gershgorin lower bound of the spectrum
            lower=np.min(d)-2*np.max(np.abs(T_offdiag))-1.0
            if lower>=0:
                return np.zeros(0),np.zeros((0,N))
            try:
                eigvals,eigvecs=la.eigh_tridiagonal(d,T_offdiag,select='v',select_range=(lower,0.0),check_finite=False)
            except la.LinAlgError: # fall back to the full dense solution
                eigvals,eigvecs=la.eigh_tridiagonal(d,T_offdiag,check_finite=False)
        eigvecs=eigvecs.T

        indexes=np.where(eigvals<0)
        eigvals,eigvecs=eigvals[indexes],eigvecs[indexes]
        if len(eigvals)==0:
            return eigvals,eigvecs.reshape(0,N)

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
            
            if self.CO2_powers is not None and self.CO2_powers[ii]!=0:
              source+=np.exp(-2*((self.x-self.CO2_positions[ii])/self.CO2_spot_radius_z)**2)*self.CO2_powers[ii]*self.CO2_laser_effective_source
            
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
            self.T=self.solve_temper_model_with_source(dt,self.times[ii+1]-self.times[ii],self.T,source)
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
    
  
        
        
    def get_ERV_at_T(self,T=None, mode_resolution_x=None):
        '''
        ERV (nm) on x_ERV for the temperature distribution T on x (None - initial ERV_0).
        mode_resolution_x is not used (kept for backward compatibility).
        '''
        if T is None or np.size(T)<1:
            return self.ERV_0
        return self.ERV_0+np.interp(self.x_ERV,self.x,np.asarray(T)-self.T_bound)*self.thermal_optical_coefficient*self.r*1e6
  
    def get_modes_at_T(self,T=None, mode_resolution_x=None):
        '''
        resonance wavelengths (nm) and mode distributions for the temperature distribution T on x
        (None - initial ERV_0).
        mode_resolution_x - step (mm) of a denser grid for the modes; None - the grid x_ERV is used.
        Returns resonance_wavelengths, (x_modes, psi_distribs), psi_distribs normalized by maximum.
        '''
        ERV=self.get_ERV_at_T(T)
        if mode_resolution_x is not None:
            x_modes=np.arange(self.x_ERV[0],self.x_ERV[-1],mode_resolution_x)
            ERV=np.interp(x_modes,self.x_ERV,ERV)
            dx=x_modes[1]-x_modes[0]
            N=np.size(x_modes)
            Tmtx=np.diag(np.full(N,2/dx**2))+np.diag(np.full(N-1,-1/dx**2),1)+np.diag(np.full(N-1,-1/dx**2),-1)
        else:
            x_modes=self.x_ERV
            Tmtx=None
        
        E,psi_distribs=self.solve_Shrodinger(ERV,Tmtx)
        resonance_wavelengths,_=self.get_detunings_from_energies(E)

        return resonance_wavelengths,(x_modes,psi_distribs)
        
    def get_modes_dynamics(self, mode_resolution_x=None):
        '''
        resonance wavelengths (nm) at every time step of T_dynamics (after solve_full_system)
        '''
        resonances=[]
        for T in self.T_dynamics:
            resonance_wavelengths,_=self.get_modes_at_T(T,mode_resolution_x)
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
        temp_emissivity=self.emissivity
        temp_caches={k:self.__dict__.pop(k) for k in ('_CN_cache','_property_tables') if k in self.__dict__}
        if callable(self.emissivity):
            try:
                pickle.dumps(self.emissivity)
            except Exception:
                print('warning: emissivity function (e.g. lambda) can not be saved, saved as None')
                self.emissivity=None
        temp_heat_exchange=self.heat_exchange if hasattr(self,'heat_exchange') else None
        if callable(temp_heat_exchange): # the table of h(T) is saved, the function itself is not needed
            self.heat_exchange='function'
        try:
            with open(f_name,'wb') as f:
                self.medium=None
                pickle.dump(self,f)
        finally:
            self.medium=temp
            self.emissivity=temp_emissivity
            if temp_heat_exchange is not None:
                self.heat_exchange=temp_heat_exchange
            self.__dict__.update(temp_caches)
            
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
    
    
