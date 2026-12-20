import numpy as np

from .microphysics import (
    alpha_H,
    diffusion_coefficient,
    sigma_pp,
    Coulomb_log,
    conductivity_class,
    viscosity_class
)
from . import constants as cst
from . import cooling_utils as cool
from .quantities import register_timescale
from .lengthscales import L_Field
from .phases import mixing_layer
from scipy.optimize import minimize_scalar

"""
# ==========================================================
# Registry
# ==========================================================
TIMESCALE_REGISTRY = {}

@dataclass
class Timescale:
    name: str
    func: Callable
    phases: Tuple[str, ...] = ("cold", "hot", "mix")

    def compute(self, context):
        sig = inspect.signature(self.func)
        kwargs = {k: v for k, v in context.items() if k in sig.parameters}
        return self.func(**kwargs)

def register_timescale(name, phases=("cold", "hot", "mix")):
    def decorator(func):
        TIMESCALE_REGISTRY[name] = Timescale(
            name=name,
            func=func,
            phases=phases
        )
        return func
    return decorator"""


# ==========================================================
# Dynamical timescales
# ==========================================================
@register_timescale("t_sc", phases=("cold","mix","hot"),
                    label=r'$t_{\mathrm{sc}}$',
                    description= "Sound-crossing time")
def t_sc(cs, L_c):
    """Sound-crossing time of the structure, 2 L_c / c_s [s]."""
    return 2.*L_c / cs

@register_timescale("t_KH", phases=("hot",),
                    label=r'$t_{\mathrm{KH}}$',
                    description= "Kelvin-Helmholtz time")
def t_KH(cs, L_c, Mach, cfg, *,k=10):
    """Kelvin-Helmholtz growth time, L_c / (k M c_s) [s], for a perturbation of wave number k (default 10)."""
    return L_c / (Mach * cs * k)

@register_timescale("t_sh", phases=("hot",),
                    label=r'$t_{\mathrm{sh}}$',
                    description= "Shearing time")
def t_sh(cs, L_c, Chi, Mach, cfg):
    """Shear-mixing time, L_c / (alpha M c_s) [s], with the mixing efficiency alpha(M) fit."""
    
    Mtot = Mach*np.sqrt(Chi)/(np.sqrt(Chi)+1)
    alpha = 0.21*(0.8*np.exp(-3*Mtot)+0.2)    
    return L_c/(Mach * cs)/alpha

@register_timescale("t_cc", phases=("hot",),
                    label=r'$t_{\mathrm{cc}}$',
                    description= "Cloud-Crushing time")
def t_cc(cs, L_c, Chi, Mach, cfg):
    """Cloud-crushing time, L_c / (alpha M c_s) * sqrt(chi) [s]."""   
    return L_c / (Mach * cs)*np.sqrt(Chi)

@register_timescale("t_adv", phases=("hot",),
                    label=r'$t_{\mathrm{adv}}$',
                    description= "Advection time")
def t_adv(cs, L_c, Mach, cfg):
    """Advection time of the hot flow past the structure, L_c / (M c_s,hot) [s] (numerator of Da, paper Eq. 31)."""
    
    return L_c / (Mach * cs)

# ========================================================================================
# Thermal conduction timescales
# ========================================================================================
@register_timescale("t_cond", phases=("cold","mix",),
                    label=r'$t_{\mathrm{cond}}$',
                    description= "Conduction time")
def t_cond(nH, T, L_c, Chi, cfg, phase_name):
    """
    Conduction time across the mixing layer, L^2 / D_eff [s], with L = L_c (cold) or 0.1 L_c (mix).
    Saturated conductivity k_eff = k_class / (1 + k_class/k_sat), set by f_sat and eps_cond.
    """
    ml = mixing_layer(phase_name, nH, T, Chi, cfg)
    L_scale = L_c if phase_name == "cold" else 0.1*L_c

    # conductivity (classical Spitzer)
    cond_class = conductivity_class(ml.T, ml.nH, cfg)

    # conductivity (saturated case)
    dT = ml.T_hot - ml.T_cold
    dl = L_Field(nH, T, Chi, cfg, phase_name)
    # Temperature-gradient scale limited to the cold-structure size (paper footnote c)
    dl = np.minimum(dl, L_c)
    dTdx = dT/dl

    # Free streaming flux
    vthe_mix = np.sqrt(8./np.pi*cst.kb_cgs*ml.T/cst.me_cgs)
    q_fs = ml.ne*cst.me_cgs*(vthe_mix**3)
    # Saturated flux:
    q_sat = q_fs * cfg.get('f_sat')
    cond_sat = q_sat / dTdx

    # effective conductivity
    n = 1
    cond_eff = np.power(np.power(cond_class,-n)+np.power(cond_sat,-n),-1/n)

    # diffusivity (mixing-layer heat capacity)
    diff_eff = (cst.gamma_cgs-1)/cst.gamma_cgs*ml.m0*cond_eff / (ml.rho*cst.kb_cgs) * cfg.get('eps_cond')
    t_L =  (L_scale**2) / diff_eff

    return t_L

# ========================================================================================
# Non-ideal MHD timescales 
# ========================================================================================
@register_timescale("t_alfven", phases=("cold","mix","hot"),
                    label=r'$t_{\mathrm{alfven}}$',
                    description= "Alfven time")
def t_alfven(L_c,B,rho):
    """Alfven crossing time, L_c / v_A [s]."""
    va = B / np.sqrt(cst.mu0_cgs*rho)
    return L_c / va

@register_timescale("t_amb", phases=("cold","mix","hot"),
                    label=r'$t_{\mathrm{AD}}$',
                    description= "Ambipilar diffusion time")
def t_amb(B,rho,nH,ne,L_c,cfg):
    """Ambipolar-diffusion time, L_c^2 / eta_A [s] (Moreno-Insertis et al. 2022, A&A 662, A42)."""
    sig_i = 1.3*(1e-9)
    nHe = (1-cfg.X)*nH/4/cfg.X
    m_all = cst.mp_cgs*nH + cst.mp_cgs*4*nHe    
    eta_A = B*B/cst.mu0_cgs / ne / sig_i /m_all
    return np.square(L_c) / eta_A

@register_timescale("t_visMHD", phases=("cold","mix","hot"),
                    label=r'$t_{\mathrm{\nu}}$',
                    description= "Viscous time")
def t_visMHD(T,rho,nH,L_c,Chi,cfg,phase_name):
    """
    Viscous time, L_c^2 / nu [s]: Braginskii viscosity, saturated over the gradient scale
    min(l_Fi, L_c), times eps_cond (Hopkins 2020, MNRAS 492, 3465).
    """
    nHe = (1-cfg.X)*nH/4/cfg.X
    ni = nH + nHe    
    mi = cst.mp_cgs*(nH+4.*nHe)/ni
    
    # Dynamical classical viscosity
    nu_class = viscosity_class(T,nH,cfg) #nu_0*(T**2.5)
    
    # Dynamical saturated viscosity
    # ions thermal velocity
    vthi = np.sqrt(cst.kb_cgs*T/mi)
    
    l_v = L_Field(nH, T, Chi, cfg, phase_name)
    # Velocity-gradient scale limited to the cold-structure size
    l_v = np.minimum(l_v, L_c)
        
    # Dynamical saturated viscosity
    #nu_sat = ni*cst.kb_cgs*T / vthi * l_v
    nu_sat = ni*mi* vthi * l_v
    
    # Effective dynamical viscosity (harmonic average order 1)
    #nu_eff =  nu_sat*(1. - np.exp(-nu_class/nu_sat)) 
    expo = 1
    nu_eff = np.power(np.power(nu_class,-expo)+np.power(nu_sat,-expo),-1/expo) 
    
    # Effective kinematic viscosity
    nu_kin = nu_eff / rho * cfg.get('eps_cond')
    
    return np.square(L_c) / nu_kin

# ========================================================================================
# Radiation transport dimensionless numbers
# ========================================================================================
@register_timescale("t_rec", phases=("cold",),
                    label=r'$t_{\mathrm{rec}}$',
                    description= "Hydrogen recombination time")
def t_rec(nH,type_rec='B'):
    """Hydrogen recombination time, 1 / (n_H alpha_H) at T = 10^4.6 K [s], case 'A' or 'B'."""
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    return 1./nH/alpha

@register_timescale("t_IF", phases=("cold",),
                    label=r'$t_{\mathrm{IF}}$',
                    description= "Ionisation Front crossing time")
def t_IF(nH,T,cfg,L_c,type_rec='B'):
    """Ionisation-front crossing time, 2 L_c n_H / Fq [s]."""
    return 2*L_c *nH/cfg.get('Fq')

# ========================================================================================
# Radiative cooling times
# ========================================================================================
@register_timescale("t_cool", phases=("cold","mix","hot"),
                    label=r'$t_{\mathrm{cool}}$',
                    description= "Cooling time")
def t_cool(n, nH, T, cfg):
    """Cooling time of the phase, e_th / (n_H^2 Lambda_net) [s] (CLOUDY tables at cfg.z, cfg.Zmetal)."""
    lnet = cool.interpolate_Lnet(np.log10(T), np.log10(nH),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE)
    cooling_rate = -lnet * nH**2
    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    # Gas at thermal equilibrium (e.g. T_c = T_eq) has no net cooling: t_cool = inf
    with np.errstate(divide="ignore"):
        return e_0 / cooling_rate


@register_timescale("t_cool_min", phases=("mix",),
                    label=r'$t_{\mathrm{cool,min}}$',
                    description= "Minimum cooling time")
def t_cool_min(nH, T, Chi, cfg):
    """
    Minimum cooling time along the isobar between T_c and T_h [s], fully ionised gas.
    Vectorised scan (cooling_utils.isobaric_minimum).
    """
    sqrt_chi = np.sqrt(Chi)
    nH_cold, T_cold = nH * sqrt_chi, T / sqrt_chi      # from the mixing layer
    return cool.isobaric_minimum(nH_cold, T_cold, T_cold * Chi, cfg, quantity="t_cool")

# ========================================================================================
# Cosmic Ray heating timescales
# ========================================================================================

@register_timescale("t_heat_pp", phases=("cold", "mix"),
                    label=r'$t_{\mathrm{heat,pp}}$',
                    description= "Proton-Pion heating time")
def t_heat_pp(T, n, cfg):
    """Hadronic (pp) cosmic-ray heating time, e_th / Q_pp [s]."""
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    sig_pp = sigma_pp(E_CR_cgs)
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # pp collision rate per CR proton
    rate_pp = n * sig_pp * cst.c_light_cgs
    
    # Approximate heating fraction (inelasticity minus escaping secondaries)
    # From Kafexhiu parameterization: κ ≈ 0.5 at high energy
    # f_heat ≈ 0.1-0.2 after subtracting gamma, e±, neutrinos
    f_heat = 0.1998  # Value I obatin from careful microphysics treatement (as set-out in the paper)
    
    # Heating rate per unit volume
    Q_had = f_heat * cfg.get('U_CR')* cst.eV_cgs * rate_pp
    
    t_heat = e_thermal / Q_had
    
    return t_heat
 
@register_timescale("t_Dnp", phases=("cold", "mix"),
                    label=r'$t_{\mathrm{Dnp}}$',
                    description= "Proton diffusion time")
def t_Dnp(L_c, B, cfg):
    """Cosmic-ray proton diffusion time across the structure, L_c^2 / D_CR [s]."""
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    
    # Get energy-dependent diffusion coefficient
    D_cr = diffusion_coefficient(B, E_CR_cgs)
    
    # Diffusion timescale
    t_diff = L_c**2 / D_cr
    
    return t_diff
 
 
@register_timescale("t_heat_stream", phases=("cold", "mix"),
                    label=r'$t_{\mathrm{heat,st}}$',
                    description= "CR streaming heating time")
def t_heat_stream(T, n, rho, L_c, B, cfg):
    """Cosmic-ray streaming heating time, e_th / (v_A P_CR / L_c) [s]."""
    # Alfvén speed
    v_A = B / np.sqrt(cst.mu0_cgs * rho)
    
    # CR pressure (approximate)
    gamma_CR = 4.0 / 3.0  # relativistic CR adiabatic index
    U_CR = cfg.get('U_CR') * cst.eV_cgs # CR energy density
    P_CR = (gamma_CR - 1.0) * U_CR
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # Streaming heating rate (approximate gradient as P_CR / L_c)
    Q_stream = v_A * P_CR / L_c
    
    t_stream = e_thermal / Q_stream
    
    return t_stream


@register_timescale("t_heat_coul_p", phases=("cold", "mix"),
                    label=r'$t_{\mathrm{heat,Coul,p}}$',
                    description= "Proton Coulomb heating time")
def t_heat_coul_p(n, ne, T, cfg):
    """Cosmic-ray proton Coulomb heating time, e_th / Q_Coul,p [s]."""
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
        
    # Coulomb logarithm
    ln_Lambda = Coulomb_log(T,n) #30.0 #Coulomb logarithm approximate value
    
    # Proton kinematics
    E_rest_p = cst.mp_cgs * cst.c_light_cgs**2
    gamma_p = 1.0 + E_CR_cgs / E_rest_p
    beta_p = np.sqrt(1.0 - 1.0 / gamma_p**2)
    v_p = beta_p * cst.c_light_cgs
    
    # Coulomb energy loss rate per proton
    coeff = 4.0 * np.pi * cst.e_cgs**4 * ln_Lambda / cst.me_cgs
    dE_dt = coeff * ne / v_p
        
    # Heating rate = CR density × energy loss rate
    Q_coul = cfg.get('U_CR')/cfg.get('E_CR_eV') * dE_dt
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # Heating timescale
    t_heat = e_thermal / Q_coul
    
    # ================================
    #  Check (Ellis version with CR dependent Coulomb log)
    
    # Proton kinetic energy -> gamma, beta
    E_erg = cfg.get('E_CR_eV') * cst.eV_cgs
    gamma = 1.0 + (E_erg / (cst.mp_cgs * cst.c_light_cgs**2))    # dimensionless quantity
        
    beta2 = 1.0 - 1.0 / gamma**2
    
    beta2_val = np.clip(beta2, 1e-8,1.0)          # dimensionless
    beta = np.sqrt(beta2_val)
    
    # Plasma frequency ω_pl = sqrt(4π e^2 ne / me)
    omega_pl = np.sqrt(4.0 * np.pi * cst.e_cgs**2 * ne / cst.me_cgs)  # [1/s]
    
    # Coulomb logarithm A_p
    # numerator and denominator are energies -> ratio is dimensionless
    num = 2.0 * gamma * cst.me_cgs * cst.c_light_cgs**2 * beta2_val
    den = cst.h_cgs / 2. / np.pi * omega_pl
    arg = (num / den)
        
    A_p = np.log(arg) - 0.5 * beta2_val
    
    # b_coul,p = (3 σ_T n_e m_e c^3 / 2β) A_p [erg/s]
    sigma_T = 6.6524*1e-25#1.97*1e-31
    prefac = 3.0 * sigma_T * ne * cst.me_cgs * cst.c_light_cgs**3 / (2.0 * beta)
    b_coul = (prefac * A_p)
    
    Q_heat_p = cfg.get('U_CR')/cfg.get('E_CR_eV') * b_coul #* 1e4
    
    # Timescale t_coul = E / |dE/dt|
    #t_heat = e_thermal / Q_heat_p
        
    return t_heat

@register_timescale("t_heat_coul_e", phases=("cold", "mix"),
                    label=r'$t_{\mathrm{heat,Coul,e}}$',
                    description= "Electron Coulomb heating time")
def t_heat_coul_e(n, ne, T, cfg):
    """Cosmic-ray electron Coulomb heating time, e_th / Q_Coul,e [s], with n_CR,e = K_pe n_CR."""
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    
    ln_Lambda = Coulomb_log(T,n) #30.0 #Coulomb logarithm approximate value
    
    # Electron kinematics
    E_rest_e = cst.me_cgs * cst.c_light_cgs**2
    gamma_e = 1.0 + E_CR_cgs / E_rest_e
    beta_e = np.sqrt(1.0 - 1.0 / gamma_e**2)
    
    # Coulomb losses (all goes to heating)
    coeff_coul = 4.0 * np.pi * cst.e_cgs**4 * ln_Lambda / (cst.me_cgs * cst.c_light_cgs)
    dE_dt_coul = coeff_coul * ne * gamma_e / beta_e
    
    # Use same n_CR as proxy (user can adjust K_pe ratio in config)
    n_CR_e = cfg.get('U_CR')/cfg.get('E_CR_eV') *cfg.get('K_pe') #Electron to proton ratio to get number density of CR electrons
    
    Q_heat_e = n_CR_e * dE_dt_coul
    
    # Thermal energy
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    t_heat = e_thermal / Q_heat_e
    
    return t_heat


## TEST function

@register_timescale("t_cool_min2", phases=("mix",),
                    label=r'$t_{\mathrm{cool,min}}$',
                    description= "Minimum cooling time (legacy)")
def t_cool_min2(nH, T, Chi, cfg):
    """
    Legacy scipy version of t_cool_min, kept for comparison (skipped when cfg.Fast_calc).
    One bounded minimisation per point, which can stop at a local minimum; on 2D maps
    one common temperature range is used for all pixels.
    """
    nH, T, Chi = np.broadcast_arrays(nH, T, Chi)

    # Inputs are the mixing-layer quantities.
    nH_c = nH * np.sqrt(Chi)
    Tcold = T / np.sqrt(Chi)
    Thot = Tcold * Chi

    def minimum_isobaric_cooling_time(nH_cold, T_cold, T_hot):
        """Minimize t_cool at fixed cold density along an isobar."""
        if (
            not np.isfinite(nH_cold)
            or not np.isfinite(T_cold)
            or not np.isfinite(T_hot)
            or nH_cold <= 0.0
            or T_cold <= 0.0
            or T_hot <= T_cold
        ):
            return np.inf

        def objective(logT):
            T_value = 10.0 ** logT

            # Isobaric evolution: nH * T = nH_cold * Tcold
            nH_value = nH_cold * T_cold / T_value

            nHe = nH_value * (1.0 - cfg.X) / (4.0 * cfg.X)
            n_total = 2.0 * nH_value + 3.0 * nHe

            lnet = float(cool.interpolate_Lnet(np.log10(T_value),np.log10(nH_value),Z=cfg.Zmetal,z=cfg.z,CIE=cfg.CIE,T_CIE=cfg.T_CIE))

            cooling_rate = -lnet * nH_value**2
            if cooling_rate <= 0.0 or not np.isfinite(cooling_rate):
                return np.inf

            thermal_energy = (
                T_value * n_total * cst.kb_cgs / (cst.gamma_cgs - 1.0)
            )
            cooling_time = thermal_energy / cooling_rate

            return cooling_time if np.isfinite(cooling_time) else np.inf

        # The objective is infinite where the gas heats (no cooling): silence the
        # resulting harmless "invalid value" warnings inside the bounded search
        with np.errstate(invalid="ignore"):
            result = minimize_scalar(
                objective,
                bounds=(np.log10(T_cold), np.log10(T_hot)),
                method="bounded",
                options={"xatol": 1e-4},
            )

        return result.fun if result.success else np.inf

    # Scalar calculation or radial/other 1D profile:
    # use local thermodynamic bounds at every sample.
    if nH.ndim <= 1:
        result = np.empty(nH.shape, dtype=float)

        for index in np.ndindex(nH.shape):
            result[index] = minimum_isobaric_cooling_time(
                nH_c[index], Tcold[index], Thot[index],)
        return result

    # 2D-map compatibility mode:
    # retain one common temperature interval and reuse unique densities.
    Tcold_global = np.mean(Tcold)
    Thot_global = np.min(Thot)

    nH_c_unique, inverse = np.unique(nH_c.ravel(), return_inverse=True)
    result_unique = np.empty(nH_c_unique.size, dtype=float)

    for index, nH_cold in enumerate(nH_c_unique):
        result_unique[index] = minimum_isobaric_cooling_time(
            nH_cold, Tcold_global, Thot_global)

    return result_unique[inverse].reshape(nH_c.shape)