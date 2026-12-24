# silica
import numpy as np
specific_heat_capacity=740 # J/kg/K
density=2.2*1e-3*1e-3 # kg/mm**3
thermal_conductivity=1.38*1e-3 # W/mm/K
refractive_index=1.444
epsilon=refractive_index**2 #refractive index
        #absorption_in_silica=1000*3.27e-09 #absorption in silica, 1/mm
absorption_in_silica=10*1.035e-6 #absorption in silica, 1/mm

heat_exchange=10*1e-6 #W/mm**2/K, used only with SNAP_ThermalModel(heat_exchange='constant')
        # thermal_expansion_coefficient=0.0107*r*1e3 #nm/K for effective radius variation
absorption=3.27e-09 #1/mm

thermal_optical_coefficient=10*1e-6 #1/K for effective radius variation


'''
Viscosity ,v1
Ojovan, M. I., “Viscosity and Glass Transition in Amorphous Oxides,” Adv. Condens. Matter Phys. 2008, 1–23 (2008)., eq (3),(4)
'''
Q_H=500e3 #J/mol, this is the activation energy at low temperatures#[1] 
Young_modulus=31e9 #Pa, Young module
t_relaxation_at_annealing_temperature=100 #s
T_annealing=1140 # Celcium degree, temperature to make silica glass soft
# saturation of ERV: R_s=10.6 nm for 62.5 mkm fiber, from the fit dR(N)=R_s(1-exp(-N/N_0)) of the calibration
# modification_response/shot_response.csv (100 ms shots, 6.8 W). Previously 18 nm (an arbitrary value).
# ERV comes from the swelling after the density change: the relative change of the cross-section area is the same
# for any fiber, so dr=eps*r/2 and the saturation is proportional to the radius (see SNAP_ThermalModel.get_ERV_max).
ERV_relaxation_per_mm_of_radius=10.6/0.0625 # nm/mm: ERV_max = ERV_relaxation_per_mm_of_radius * r_out
maximum_ERV_per_square_mm=10.6/np.pi/(0.0625)**2 # old scaling ERV_max ~ r**2, not used

'''
Fraction of the CO2 laser power (10.6 um) hitting the fiber that is absorbed (the rest is reflected).
Fresnel reflection (n~2.2 at 10.6 um) averaged over the cylinder cross-section, all transmitted light absorbed
(absorption depth is a few um):
 0.85 - normal incidence (flat surface)
 0.76 - linear polarization, E along the fiber axis
 0.90 - linear polarization, E across the fiber axis
 0.83 - unpolarized
'''
CO2_absorbed_fraction=0.83
R=8.31 #J/mol/K

def viscosity_v1(T):
    '''
    T in C
    '''
    return np.exp(Q_H/R*(1/(T+273)-1/(T_annealing+273)))*t_relaxation_at_annealing_temperature*Young_modulus


'''
 R. H. Doremus, "Viscosity of silica," J. Appl. Phys. 92, 7619–7629 (2002).
 eta = 3.8e-13*exp(712 kJ/mol / RT) Pa*s, T in KELVIN, for 1100-1400 C;
 above 1400 C the activation energy is lower, 515 kJ/mol (the curve is continued continuously from 1400 C).
 Check: eta=1e12 Pa*s (annealing point) at 1251 C, literature 1140-1215 C.
'''
Q_low=712000 # J/mol, below T_viscosity_break
Q_high=515000 # J/mol, above T_viscosity_break
T_viscosity_break=1400 # C

def viscosity(T):
    '''
    T in C, returns Pa*s
    '''
    T_K=np.asarray(T,dtype=np.float64)+273.15
    T_b=T_viscosity_break+273.15
    with np.errstate(over='ignore'):
        eta_low=3.8e-13*np.exp(Q_low/R/T_K)
        eta_high=3.8e-13*np.exp(Q_low/R/T_b)*np.exp(Q_high/R*(1/T_K-1/T_b))
    return np.where(T_K<T_b,eta_low,eta_high)

def viscosity_celsius_legacy(T):
    '''
    version used before 2026.12.07: Doremus formula with T substituted in C (instead of K).
    Equivalent to the material being 273 K colder. Kept only to reproduce old results.
    '''
    with np.errstate(over='ignore'):
        return 3.8*1e-13*np.exp(712000/R/(T))


'''
Temperature dependent properties (used by SNAP_ThermalModel if temperature_dependent_properties=True)
'''
def specific_heat_capacity_T(T):
    '''
    T in C, returns J/kg/K.
    Polynomial for silica glass (T in K) valid up to ~1500 K: 738 J/kg/K at 300 K, 1172 at 1000 K, 1259 at 1500 K
    (cf. NIST-JANAF SiO2: 74.0 J/mol/K = 1231 J/kg/K at 1500 K). Above 1500 K it is kept constant
    (the polynomial diverges there).
    '''
    T_K=np.clip(np.asarray(T,dtype=np.float64)+273.15,273.15,1500.0)
    return -120+4.56*T_K-(7.38e-3)*T_K**2+(6.59e-6)*T_K**3-(3.05e-9)*T_K**4+(5.72e-13)*T_K**5

def thermal_conductivity_T(T):
    '''
    T in C, returns W/mm/K.
    k = density*Cp(T)*D(T); thermal diffusivity D goes linearly from 8.5e-7 m^2/s at 300 K
    (gives k=1.38 W/m/K) to 7e-7 m^2/s at 1500 K and stays constant above
    (Yang et al., J. Appl. Phys. 106, 103106 (2009): D~7e-7 m^2/s and k~2 W/m/K up to 2000 K,
    radiative transport inside the glass is negligible). Gives k=1.94 W/m/K above 1500 K.
    '''
    T_K=np.clip(np.asarray(T,dtype=np.float64)+273.15,300.0,1500.0)
    D=(8.5e-7+(7e-7-8.5e-7)*(T_K-300)/1200)*1e6 # mm^2/s
    return density*specific_heat_capacity_T(T)*D


'''
Emissivity (grey-body coefficient) of the fiber surface for the radiative losses.
Either a number or a function of T (in C).
0.92 is the value used before (bulk silica in the far IR). Note that silica is transparent below ~4 um,
where the thermal radiation at 1000-2000 C mostly is, so for thin fibers the effective total
emissivity at high temperatures can be much lower (e.g. ~0.26 for 1 mm silica wall at 1300 K).
'''
emissivity=0.92

# 3.8共10兲⫺13 exp共712 000/RT兲, #
    
    