'''
Created on Fri Sep 25 

@author: Ilya Vatnik

v.2

After papers 
1. Sumetsky, M. Theory of SNAP devices: basic equations and comparison with the experiment. Opt. Express 20, 22537 (2012).
2. Vitullo, D. L. P., Zaki, S., Jones, D. E., Sumetsky, M. & Brodsky, M. Coupling between waveguides and microresonators: the local approach. Opt. Express 28, 25908 (2020).
'''
__version__='3.0'
__date__='2026.12.07'
# 3.0: ALL LENGTHS IN MM: x, R_0 in mm; taper Csquared, ReD, ImD_exc in 1/mm (were mkm and 1/mkm).
#      ERV stays in nm, wavelengths and res_width in nm. Non-uniform grid x is supported.
# 2.10: solve_Shrodinger uses the tridiagonal eigensolver (same results, much faster); bottleneck is optional

import numpy as np
try:
    import bottleneck as bn
except ImportError: # bottleneck only speeds up nansum in the Green functions
    bn=np
from scipy import sparse
import scipy.linalg as la
import matplotlib.pyplot as plt
import pickle
import scipy.signal
import scipy.integrate

LIGHT_SPEED=299792458 # m/s

# class Taper():
    

class SNAP():
    
# =============================================================================
#     initialization functions
# =============================================================================
    @classmethod
    def loader(SNAP,f_name='SNAP object'):
        with open(f_name,'rb') as f:
            return pickle.load(f)
        

    
    def __init__(self,x=None,ERV=None,Wavelengths=None,lambda_0=1550,taper_absS=0.9,taper_phaseS=0,taper_ReD=0.2,taper_ImD_exc=0.1,taper_Csquared=10,
                 res_width=1e-4,R_0=62.5e-3,refractive_index=1.45): 
        '''
        x                - grid along the fiber axis, mm (may be non-uniform)
        ERV              - effective radius variation on x, nm; convention delta_lambda/lambda_0 = ERV/(R_0*n)
        Wavelengths      - wavelengths for the transmission, nm
        lambda_0         - cutoff wavelength of the undisturbed cylinder, nm
        taper_absS, taper_phaseS - |S_0| and phase of S_0 (in parts of pi) of the taper
        taper_ReD, taper_ImD_exc, taper_Csquared - taper parameters, 1/mm
        res_width        - HWHM of the resonance due to inner losses, nm
        R_0              - fiber radius, mm
        refractive_index - cladding refractive index
        '''
        self.res_width=res_width    # nm, HWHM of the resonance (Lorentzian 1/(E-E_n+i*Gamma)), inner losses of resonator
        self.R_0=R_0                  ## mm, Fiber radius
        self.refractive_index=refractive_index                 ## Cladding refractive index
        
        self.lambda_0=lambda_0  # nm, resonance wavelength for the undisturbed cylinder
        
        # ERV convention: delta_lambda/lambda_0 = ERV/(R_0*n)
        self.ERV=ERV # nm
        self.x=None  # mm
        self.N=None
        self.U=None
        self._Tmtx_custom=None
        if x is not None:
            self._set_grid(x)
            

        
        self.transmission=None
        self.lambdas=Wavelengths
        self.need_to_update_transmission=True
        
        self.taper_absS=taper_absS  
        self.taper_phaseS=taper_phaseS  # * pi, this parameter is in parts of one pi
        self.taper_Csquared=taper_Csquared # 1/mm
        self.taper_ReD=taper_ReD # 1/mm
        self.taper_ImD_exc=taper_ImD_exc # 1/mm
        
        
        self.mode_distribs=None
        self.mode_wavelengths=None
        self.mode_lengths=None
        self.eigvals=None
        self.eigvecs=None
        self.mode_number=None
        
        self.Cmap='jet'
        
        self.ERV_params=None
        self.fig=None
        
        self.only_bound_states=True # if False, Green function includes all eigenstates of the box (needed near and below lambda_0, e.g. for uniform fiber)
        self._update_derived_params()
        
    def _set_grid(self,x):
        '''
        grid x (mm), possibly non-uniform.
        -d2/dx2 is discretized by the three-point scheme for a non-uniform grid,
            -2/(h_{i-1}+h_i) * [ (psi_{i+1}-psi_i)/h_i - (psi_i-psi_{i-1})/h_{i-1} ],
        with psi=0 one step beyond the ends (the same as before for a uniform grid).
        With weights w_i=(h_{i-1}+h_i)/2 the problem becomes symmetric: phi=sqrt(w)*psi,
        and integral(psi**2 dx)=sum(w*psi**2)=sum(phi**2).
        '''
        x=np.asarray(x,dtype=float)
        if np.any(np.diff(x)<=0):
            raise ValueError('x must be strictly increasing')
        self.x=x
        self.N=len(x)
        h=np.diff(x)
        self.dx=h[0]
        h_ext=np.concatenate(([h[0]],h,[h[-1]]))   # h_{-1}=h_0, h_{N-1}=h_{N-2}
        self.weights=0.5*(h_ext[:-1]+h_ext[1:])     # w_i, mm
        A_diag=1/h_ext[:-1]+1/h_ext[1:]             # symmetric matrix W*(-d2/dx2)
        self._T_diag=A_diag/self.weights
        self._T_offdiag=-1/h/np.sqrt(self.weights[:-1]*self.weights[1:])
        self.uniform_grid=bool(np.allclose(h,h[0],rtol=1e-6,atol=0))

    @property
    def Tmtx(self):
        '''dense (symmetrized) kinetic matrix -d2/dx2; kept for backward compatibility'''
        if getattr(self,"_Tmtx_custom",None) is not None:
            return self._Tmtx_custom
        return np.diag(self._T_diag)+np.diag(self._T_offdiag,1)+np.diag(self._T_offdiag,-1)

    @Tmtx.setter
    def Tmtx(self,value):
        '''a user-defined kinetic matrix (for a uniform grid, acts on psi*sqrt(dx))'''
        self._Tmtx_custom=np.asarray(value)
        self.eigvals=None
        self.eigvecs=None
        self.need_to_update_transmission=True

    def _update_derived_params(self):
        '''
        recalculate everything that depends on fiber parameters and drop cached modes
        '''
        self.k0=2*np.pi*self.refractive_index/(self.lambda_0*1e-6) # in 1/mm
        self.res_width_norm=8*np.pi**2*self.refractive_index**2/(self.lambda_0*1e-6)**3*self.res_width*1e-6 # 1/mm**2
        if self.ERV is not None:
            self.U=-2*self.k0**2*np.asarray(self.ERV)*(1e-6)/self.R_0/self.refractive_index # ERV nm -> mm
        self.eigvals=None
        self.eigvecs=None
        self.need_to_update_transmission=True
        
        
    def set_only_bound_states(self,only_bound_states=True):
        self.only_bound_states=only_bound_states
        self.eigvals=None
        self.eigvecs=None
        self.need_to_update_transmission=True
        
    def set_fiber_params(self,res_width=None,R_0=None,n=None):
        if res_width is not None:
            self.res_width=res_width    # in nm, resonance width corresponding to inner losses of resonator
        if R_0 is not None:
            self.R_0=R_0                  ## Fiber radius, in mm
        if n is not None:
            self.refractive_index=n                 ## Cladding refractive index
        self._update_derived_params()
            
    def get_fiber_params(self,**a):
        return self.res_width,self.R_0,self.refractive_index
            

    
    def set_taper_params(self,absS=None,phaseS=None,ReD=None,ImD_exc=None,Csquared=None):
        if absS is not None:
            if absS>1:
                print('abs(S_0) cannot be larger then 1! S_0 is kept to {}'.format(self.taper_absS))
            else:
                self.taper_absS=absS
                self.need_to_update_transmission=True
                
        if phaseS is not None:
            self.taper_phaseS=phaseS
            self.need_to_update_transmission=True
        
        if Csquared is not None:
            self.taper_Csquared=Csquared # 1/mm
            self.need_to_update_transmission=True
        if ReD is not None:
            self.taper_ReD=ReD
            self.need_to_update_transmission=True
        if ImD_exc is not None:
            self.taper_ImD_exc=ImD_exc
            self.need_to_update_transmission=True    
        
          
    def get_taper_params(self):
        return self.taper_absS,self.taper_phaseS,self.taper_ReD,self.taper_ImD_exc,self.taper_Csquared
    
# =============================================================================
# core deriving functions    
# =============================================================================
    def min_imag_D(self):
        taper_ReS=self.taper_absS*np.cos(self.taper_phaseS*np.pi)
        return self.taper_Csquared*(1-taper_ReS)/(1-self.taper_absS**2)
    
    def critical_Csquared(self):
        taper_ReS=self.taper_absS*np.cos(self.taper_phaseS*np.pi)
        taper_ImD=self.taper_ImD_exc+self.min_imag_D()
        return self.taper_absS**2*taper_ImD/taper_ReS
    
    def critical_Csquared_1(self,x_0,number_of_level=0):
        _,eigvecs=self._get_eigen()
        i=np.argmin(abs(self.x-x_0))
        num=np.imag(self.S()*self.complex_D_exc())+self.res_width_norm/eigvecs[number_of_level,i]**2
        
        taper_ReS=self.taper_absS*np.cos(self.taper_phaseS*np.pi)
        denum=1-taper_ReS*(1-taper_ReS)/(1-self.taper_absS**2)
        return num/denum
    
    
    def critical_Csquared_2(self):
        taper_ReS=self.taper_absS*np.cos(self.taper_phaseS*np.pi)
        return self.taper_ImD_exc*self.taper_absS**2*(1-self.taper_absS**2)/(taper_ReS-self.taper_absS**2)
        
    
    
    def D(self):
        return self.taper_ReD+1j*(self.taper_ImD_exc+self.min_imag_D())
    
    def complex_D_exc(self):
        return self.taper_ReD+1j*(self.taper_ImD_exc)
    
    def S(self):
        return self.taper_absS*np.exp(1j*self.taper_phaseS*np.pi)
        
        
    def solve_Shrodinger(self, normalized_on_integral=False, only_bound_states=True):
        
                
        '''
        by default, modes are normilazed such that max(|Z|)=1
        If normalized_on_integral - normalization integral(Z**2 dx)=1 (dx in mm), which is needed for the Green function
        only_bound_states - keep only states with E<0 (wavelengths > lambda_0)
        Returns eigvals (ascending) and eigvecs with shape (number_of_modes, N)
        '''
        U=np.zeros(self.N) if self.U is None else self.U
        if getattr(self,"_Tmtx_custom",None) is None: # tridiagonal Hamiltonian: fast solver
            d=self._T_diag+U
            e=self._T_offdiag
            if only_bound_states:
                (eigvals,eigvecs)=la.eigh_tridiagonal(d,e,select='v',select_range=(-np.inf,0),check_finite=False)
            else:
                (eigvals,eigvecs)=la.eigh_tridiagonal(d,e,check_finite=False)
            eigvecs=eigvecs.T # rows are phi=sqrt(w)*psi with sum(phi**2)=1
            eigvecs=eigvecs/np.sqrt(self.weights)  # integral (psi**2 dx) =1
        else: # Tmtx was set by the user
            (eigvals,eigvecs)=la.eigh(self._Tmtx_custom+np.diag(U),check_finite=False)
            eigvecs=eigvecs.T
            if only_bound_states:
                indexes=np.where(eigvals<0)
                eigvals,eigvecs=eigvals[indexes],eigvecs[indexes]
            eigvecs=eigvecs/np.sqrt(self.dx)
        
        if not normalized_on_integral:
            eigvecs=eigvecs/np.max(np.abs(eigvecs),axis=1)[:,None]
        
        return eigvals,eigvecs
    
    def _get_eigen(self):
        '''
        cached eigvals and eigvecs normalized on integral (psi**2 dx)=1
        '''
        if self.eigvals is None:
            self.eigvals,self.eigvecs=self.solve_Shrodinger(normalized_on_integral=True,only_bound_states=self.only_bound_states)
        return self.eigvals,self.eigvecs
    
    

    def get_delay(self,z1,z2,wavelength):
        '''
        group delay (ns) between z1 and z2 (mm) at the wavelength (nm)
        '''
        ind1=np.argmin(abs(z1-self.x))
        ind2=np.argmin(abs(z2-self.x))
        ERV=np.asarray(self.ERV)[ind1:ind2]
        integral=scipy.integrate.trapezoid(1/np.sqrt(1-(wavelength/self.lambda_0)**2 * (1-2*ERV*(1e-6)/self.R_0/self.refractive_index)),
                                           x=self.x[ind1:ind2]) # mm
        return self.refractive_index*integral*1e-3/LIGHT_SPEED*1e9 # ns

    
    def find_modes(self,plot_at_spectrogram=False):
        '''
    

        Parameters
        ----------
        plot_at_spectrogram : TYPE, optional
            DESCRIPTION. The default is False.

        Returns
        -------
        mode_wavelengths: np array
            wavelengths in nm 
        mode_distribs
            Array of mode distribs, normalized such that max(Z)=1

        '''
        
        eigvals,eigvecs=self._get_eigen()
        
        wavelengths=self.lambda_0-eigvals*self.lambda_0/(2*self.k0**2)
        indexes=np.where(wavelengths>self.lambda_0)
        self.mode_wavelengths=wavelengths[indexes]
        distribs=eigvecs[indexes]
        self.mode_distribs=distribs/np.max(np.abs(distribs),axis=1)[:,None]
        self.mode_number=len(self.mode_wavelengths)
        if plot_at_spectrogram:
            for mode in self.mode_wavelengths:
                self.fig.axes[0].axhline(mode, color='black')
        return self.mode_wavelengths,self.mode_distribs.T
    
    def calculate_mode_lengths(self):
        '''
        Lq = integral (Z**2)dz with max|Z|=1, mm
        '''
        self._ensure_modes()
        self.mode_lengths=np.sum(self.mode_distribs**2*self.weights[None,:],axis=1)
    
    def get_FSR(self,number_of_modes=None):
        if number_of_modes==None:
            number_of_modes=len(self.mode_wavelengths)
        freqs=LIGHT_SPEED/self.mode_wavelengths[:number_of_modes] # in GHz
        diff=np.diff(freqs)
        return diff
        
        
    def get_Dint(self,pump_mode,number_of_modes=None):
        '''
        return Dint in GHz
        '''
        if number_of_modes==None:
            number_of_modes=len(self.mode_wavelengths)
        freqs=LIGHT_SPEED/self.mode_wavelengths[:number_of_modes] # in GHz
        diff=np.diff(freqs)
        if pump_mode==0:
            FSR=diff[0]
        elif pump_mode>=len(diff):
            FSR=diff[-1]
        else:
            FSR=(diff[pump_mode]+diff[pump_mode-1])/2
        linspace=np.arange(0,number_of_modes)-pump_mode
        mu_by_FSR=(linspace)*(np.ones(np.shape(freqs)).T*FSR).T
        Dint=freqs-mu_by_FSR-freqs[pump_mode]
        return Dint
    
    
    def _ensure_modes(self):
        if self.mode_wavelengths is None:
            self.find_modes()
    
    def plot_FSR(self,number_of_modes=None):
        '''
        plot axial FSR (MHz) between modes q and q+1 versus axial mode number q
        q=0 is the fundamental axial mode (longest wavelength)
        '''
        self._ensure_modes()
        FSR=self.get_FSR(number_of_modes)*1e3 # GHz -> MHz
        q=np.arange(len(FSR))
        fig=plt.figure()
        plt.plot(q,FSR,'o-')
        plt.xlabel('Axial mode number q')
        plt.ylabel(r'FSR$_q=\nu_{q+1}-\nu_q$, MHz')
        plt.title('Axial FSR')
        plt.grid(True)
        plt.tight_layout()
        return fig
    
    def plot_Dint(self,pump_mode,number_of_modes=None):
        '''
        plot integrated dispersion Dint (MHz) versus axial mode number q
        Dint_q = nu_q - nu_pump - (q-pump_mode)*FSR, FSR is taken at the pump mode
        q=0 is the fundamental axial mode (longest wavelength)
        '''
        self._ensure_modes()
        Dint=self.get_Dint(pump_mode,number_of_modes)*1e3 # GHz -> MHz
        q=np.arange(len(Dint))
        fig=plt.figure()
        plt.plot(q,Dint,'o-')
        plt.plot(q[pump_mode],Dint[pump_mode],'r*',markersize=12,label='pump, q={}'.format(pump_mode))
        plt.axhline(0,color='gray',lw=0.8)
        plt.xlabel('Axial mode number q')
        plt.ylabel(r'D$_{int}$, MHz')
        plt.title('Integrated dispersion')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        return fig
    
    
    def GreenFunctionXX(self,eigvals,eigvecs,wavelength):
        '''
        G(x,x) for all x. eigvecs must be normalized on integral (psi**2 dx)=1
        '''
        E=-2*self.k0**2*(wavelength-self.lambda_0)/self.lambda_0
        return bn.nansum(eigvecs.T**2/(E-eigvals+1j*self.res_width_norm),1) 
    

    
    def GreenFunction(self,eigvals,eigvecs,wavelength,x1,x2):
        ind_1=np.argmin(abs(self.x-x1))
        ind_2=np.argmin(abs(self.x-x2))
        
        E=-2*self.k0**2*(wavelength-self.lambda_0)/self.lambda_0
        return bn.nansum(eigvecs[:,ind_1]*eigvecs[:,ind_2]/(E-eigvals+1j*self.res_width_norm)) 
        

    

    def derive_transmission(self,show_progress=False):
        taper_D=self.D()
        taper_S=self.S()
        T=np.zeros((len(self.lambdas),len(self.x)))
        eigvals,eigvecs=self._get_eigen()
        for ii,wavelength in enumerate(self.lambdas):
            if ii%50==0 and show_progress: print('Deriving T for wl={}, {} of {}'.format(wavelength,ii,len(self.lambdas)))
            G=self.GreenFunctionXX(eigvals,eigvecs,wavelength)
            ComplexTransmission=(taper_S-1j*self.taper_Csquared*G/(1+taper_D*G))  ## 
            T[ii,:]=abs(ComplexTransmission)**2 
        self.need_to_update_transmission=False
        self.transmission=T
        if np.amax(T)>1:
            print('Some error in the algorimth! Transmission became larger than 1')
        return self.x, self.lambdas,self.transmission
    
    def GreenFunctionForTwoTapers(self,eigvals,eigvecs,wavelength,x_0):
        ind_1=np.argmin(abs(self.x-x_0))
        E=-2*self.k0**2*(wavelength-self.lambda_0)/self.lambda_0
        return bn.nansum(eigvecs[:,ind_1]*eigvecs.T/(E-eigvals+1j*self.res_width_norm),1) 
    
    
    def derive_transmission_2_tapers(self,x_0,S12_0=0,show_progress=False,**kwargs):
        '''
        derive transmission amplitude from the input taper at x_0 to the output taper at x (scanned along self.x),
        both tapers having equal parameters (C1=C2=C, D1=D2=D).
        Two point perturbations D*delta(x-x_0)+D*delta(x-x1) are taken into account exactly (Dyson equation for 2x2 matrix):
            S12 = S12_0 - i*C1*C2^* * G12/((1+D1*G11)*(1+D2*G22)-D1*D2*G12**2),
        where G_ij is the Green function of the bare fiber (without tapers).
        For uniform fiber this reduces to Eqs. (2),(3) from Yang Y, Sumetsky M. In situ observation of slow and tunnelling light 
        at the cutoff wavelength of an optical fiber. Opt Lett 2020;45:762. https://doi.org/10.1364/OL.384514
        S12_0 - nonresonant part of the transmission between tapers, ideally 0
        Returns x, lambdas, |S12|**2
        '''
        taper_D=self.D()
        C1C2=self.taper_Csquared
        T=np.zeros((len(self.lambdas),len(self.x)))
        eigvals,eigvecs=self._get_eigen()
        ind_0=np.argmin(abs(self.x-x_0))
        for ii,wavelength in enumerate(self.lambdas):
            if ii%50==0 and show_progress: print('Deriving T for wl={}, {} of {}'.format(wavelength,ii,len(self.lambdas)))
            G22=self.GreenFunctionXX(eigvals,eigvecs,wavelength) # at output taper, for all x
            G12=self.GreenFunctionForTwoTapers(eigvals,eigvecs,wavelength,x_0)
            G11=G22[ind_0]
            G_D=G12/((1+taper_D*G11)*(1+taper_D*G22)-taper_D**2*G12**2)
            ComplexTransmission=S12_0-1j*C1C2*G_D
            T[ii,:]=abs(ComplexTransmission)**2 
        self.need_to_update_transmission=True # self.transmission now holds S12, not S11
        self.transmission=T
        if np.amax(T)>1:
            print('Some error in the algorimth! Transmission became larger than 1')
        return self.x, self.lambdas,self.transmission
        
    
# =============================================================================
#     These functions are for debugging
# =============================================================================
    def _derive_transmission_test(self,psi_function):
        taper_D=self.D()
        taper_S=self.S()
        T=np.zeros((len(self.lambdas),len(self.x)))
        for ii,wavelength in enumerate(self.lambdas):
            E=-2*self.k0**2*(wavelength-self.lambda_0)/self.lambda_0
            G=psi_function**2/(E+1j*self.res_width_norm) 
            ComplexTransmission=(taper_S-1j*self.taper_Csquared*G/(1+taper_D*G))  ## 
            T[ii,:]=abs(ComplexTransmission)
        self.transmission=T
        if np.amax(T)>1:
            print('Some error in the algorimth! Transmission became larger than 1')
        return self.x, self.lambdas,self.transmission   
    
    def _calculate_GreenFunction_squared_at_point(self,x0):
        index_x=np.argmin(abs(self.x-x0))
        G2=np.zeros(len(self.lambdas))
        eigvals,eigvecs=self._get_eigen()
        for ii,wavelength in enumerate(self.lambdas):
            G2[ii]=abs(self.GreenFunction(eigvals,eigvecs,wavelength,self.x[index_x],self.x[index_x]))**2
   
        return G2
##################################  

# =============================================================================
#   processing      
# =============================================================================
    def find_modes_old(self,prominence_factor=3):
        if self.need_to_update_transmission:
            self.derive_transmission()
        T_shrinked=np.nanmean(abs(self.transmission-np.nanmean(self.transmission,axis=0)),axis=1)
        mode_indexes,_=scipy.signal.find_peaks(T_shrinked,prominence=np.std(T_shrinked)*prominence_factor)
        temp=np.sort(self.lambdas[mode_indexes])
        self.mode_wavelengths=np.array([x for x in temp if x>self.lambda_0])
        return self.mode_wavelengths
    

    
    def get_spectrum(self,x):
        if self.need_to_update_transmission:
            self.derive_transmission()
        i=np.argmin(abs(self.x-x))
        return self.lambdas,self.transmission[:,i]


# =============================================================================
#  plotting, printing etc 
# =============================================================================

    
     
    def plot_spectrum(self,x,scale='lin'):
        w,l=self.get_spectrum(x)
        fig=plt.figure(3)
        if scale=='lin':
            plt.plot(w,l)
            plt.ylabel('Transmission')
        elif scale=='log':
            plt.plot(w,10*np.log10(l))
            plt.ylabel('Transmission, dB')
        plt.xlabel('Wavelength,nm')     
        return fig
    
    def plot_spectrogram(self,scale='lin',ERV_axis=True,plot_ERV=False,amplitude=False):
        wave_max=max(self.lambdas)
        
        def _convert_ax_Wavelength_to_Radius(ax_Wavelengths):
            """
            Update second axis according with first axis.
            """
            y1, y2 = ax_Wavelengths.get_ylim()
            nY1=(y1-self.lambda_0)/wave_max*self.R_0*self.refractive_index*1e6 # nm
            nY2=(y2-self.lambda_0)/wave_max*self.R_0*self.refractive_index*1e6
            ax_Radius.set_ylim(nY1, nY2)
            
        def _forward(x):
            return (x-self.lambda_0)/wave_max*self.R_0*self.refractive_index*1e6

        def _backward(x):
            return self.lambda_0 + wave_max*x/self.R_0/self.refractive_index/1e6
    
    
        if self.need_to_update_transmission:
            self.derive_transmission()
        fig=plt.figure()
        plt.clf()
        ax_Wavelengths = fig.subplots()
        if amplitude:
            temp=np.sqrt(self.transmission)
        else:
            temp=self.transmission
        if scale=='log':
            temp=10*np.log10(temp)
        x=np.asarray(self.x); w=np.asarray(self.lambdas)
        def _is_uniform(a):
            d=np.diff(a)
            return np.allclose(d,d[0],rtol=1e-3,atol=0)
        if _is_uniform(x) and _is_uniform(w):
            # fast path: draw as a single image; ranges are cell edges
            dx2=(x[1]-x[0])/2; dw2=(w[1]-w[0])/2
            im = ax_Wavelengths.pcolorfast((x[0]-dx2,x[-1]+dx2),(w[0]-dw2,w[-1]+dw2),temp,cmap=self.Cmap)
        else:
            im = ax_Wavelengths.pcolormesh(x,w,temp,cmap=self.Cmap,shading='nearest')
        if scale=='lin':
            plt.colorbar(im,ax=ax_Wavelengths,pad=0.12,label='Transmission')
        elif scale=='log':
            plt.colorbar(im,ax=ax_Wavelengths,pad=0.12,label='Transmission,dB')                
        ax_Wavelengths.set_xlabel('Position, mm')
        ax_Wavelengths.set_ylabel('Wavelength, nm')
        if ERV_axis:
            # ax_Radius = ax_Wavelengths.secondary_yaxis('right', functions=(_forward,_backward))
            ax_Radius = ax_Wavelengths.twinx()
            ax_Wavelengths.callbacks.connect("ylim_changed", _convert_ax_Wavelength_to_Radius)
            ax_Radius.set_ylabel('Variation, nm')
        plt.title('simulation')
        if plot_ERV:
            ax_Radius.plot(self.x,self.ERV)
            _convert_ax_Wavelength_to_Radius(ax_Wavelengths)
            # plt.gca().set_xlim((self.x[0],self.x[-1]))
        plt.tight_layout()
        self.fig=fig
        return fig
    
    
    def plot_ERV(self):
        fig=plt.figure(2)  
        plt.clf() 
        plt.plot(self.x,self.ERV)
        plt.title('ERV')
        plt.xlabel('Position, mm')
        plt.ylabel('Variation, nm')
        return fig
        
    def save(self,f_name='SNAP object'):
        with open(f_name,'wb') as f:
            return pickle.dump(self,f)
        
           
    def print_taper_params(self):
        print('absS={},phaseS={}*pi,ReD={},ImD_exc={},Csquared={}'.format(*self.get_taper_params()))
        
        
        
def load_model(file_name):
    with open(file_name,'rb') as f:
        return pickle.load(f)



        
if __name__=='__main__':

    
    N=600
    lambda_0=1000
    R_0=0.1 # mm
    
    A=10 ## maximum cariation in nm!!
    sigma=0.16 # mm
    p=1
    def ERV(x):
        if abs(x)<=sigma:
           return A*(1-(x/sigma)**2)
        # return A*np.exp(-(x**2/2/sigma**2)**p)
        else:
           return 0
#            return ERV(5)-1/2*(x)**2
    
    
    wave_min,wave_max,res=lambda_0-0.01,lambda_0*(1+A*1e-6/R_0*1.2), 1e-4
    
    x=np.linspace(-1,1,N) # mm
    lambda_array=np.arange(wave_min,wave_max,res)
    
    ERV=np.array(list(map(ERV,x)))
    
    SNAP=SNAP(x,ERV,lambda_array,lambda_0=lambda_0,res_width=1e-4,R_0=R_0)
    SNAP.set_taper_params(absS=np.sqrt(0.8),phaseS=0.0,ReD=0.00,ImD_exc=0e-3,Csquared=0.01) # 1/mm
    fig=SNAP.plot_spectrogram(plot_ERV=True,scale='log')
    # plt.xlim((-150,150))
    # SNAP.plot_ERV()
    SNAP.plot_spectrum(0,scale='log')
    # plt.xlim((1552.46,1552.5))
    # print(SNAP.find_modes())
    # print(SNAP.critical_Csquared())
    # modes,m_distribs=SNAP.find_modes(plot_at_spectrogram=True)
    # plt.figure()
    # plt.plot(x,m_distribs**2)
    # SNAP.save()
    
    
        
    
    


