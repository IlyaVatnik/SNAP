# silica

specific_heat_capacity=760 # J/kg/K
density=5.37*1e-3*1e-3 # kg/mm**3
thermal_conductivity=3*1e-3 # W/mm/K
refractive_index=1.9
epsilon=refractive_index**2 #refractive index
        #absorption_in_silica=1000*3.27e-09 #absorption in silica, 1/mm
absorption_in_silica=10*1.035e-6 #absorption in silica, 1/mm

heat_exchange=10*1e-6 #W/mm**2/K, used only with SNAP_ThermalModel(heat_exchange='constant')
        # thermal_expansion_coefficient=0.0107*r*1e3 #nm/K for effective radius variation
absorption=3.27e-09 #1/mm

thermal_optical_coefficient=10*1e-6 #1/K for effective radius variation