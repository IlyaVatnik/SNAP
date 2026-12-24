# sapphire (single-crystal alpha-Al2O3)
import numpy as np

specific_heat_capacity=779 # J/kg/K at 300 K (NIST SRM 720); temperature dependence below
density=3.98*1e-3*1e-3 # kg/mm**3
thermal_conductivity=35*1e-3 # W/mm/K at 300 K (~33-35 W/m/K, weakly anisotropic); temperature dependence below
refractive_index=1.746 # ordinary ray at 1.55 um
epsilon=refractive_index**2

absorption=None #1/mm, need to be checked!!

heat_exchange=10*1e-6 #W/mm**2/K, used only with SNAP_ThermalModel(heat_exchange='constant'), natural convection; need to be checked
        # thermal_expansion_coefficient=0.0107*r*1e3 #nm/K for effective radius variation

thermal_optical_coefficient=0 #1/K for effective radius variation

'''
Fraction of the CO2 laser power (10.6 um) hitting a sapphire cylinder that is absorbed.
At 10.6 um (943 cm^-1, above the phonon bands) the ordinary-ray Lorentz-oscillator model
(Barker, Phys. Rev. 132, 1474 (1963)) gives N = 0.65 + 0.034i: R = 0.05 at normal incidence,
absorption depth ~25 um. Since n < 1, light at incidence angles above arcsin(n) = 40 deg is almost totally
reflected, so averaged over the cylinder cross-section:
 0.64 - E along the cylinder axis
 0.73 - E across the axis
 0.69 - unpolarized
(with 3 times stronger absorption k: 0.72 / 0.82 / 0.77).
Before December 2026 the whole hitting power was assumed absorbed (1).
'''
CO2_absorbed_fraction=0.69

'''
Temperature dependent properties (used by SNAP_ThermalModel if temperature_dependent_properties=True)
'''
# NIST SRM 720 (synthetic sapphire), Ditmars et al. / Archer (1993): K -> J/kg/K
_Cp_table_K=np.array([273.15,300,350,400,450,500,550,600])
_Cp_table=np.array([718,779,872,942,997,1041,1075,1103])

def specific_heat_capacity_T(T):
    '''
    T in C, returns J/kg/K. Interpolated NIST SRM 720 data, 273-600 K; kept constant outside
    (above 600 K Cp grows further, to ~1180 J/kg/K at 1000 K - extend the table for hotter cases).
    '''
    T_K=np.asarray(T,dtype=np.float64)+273.15
    return np.interp(T_K,_Cp_table_K,_Cp_table)

def thermal_conductivity_T(T):
    '''
    T in C, returns W/mm/K. Umklapp regime above the room temperature: k ~ 1/T,
    k = 35 W/m/K * 300 K / T (Cahill et al. data 120-750 K are close to this).
    '''
    T_K=np.clip(np.asarray(T,dtype=np.float64)+273.15,250.0,None)
    return thermal_conductivity*300.0/T_K
