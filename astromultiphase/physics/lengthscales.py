import numpy as np

from . import constants as cst
from .microphysics import Coulomb_log,alpha_H, conductivity_class, viscosity_class
from . import cooling_utils as cool
from .quantities import register_lengthscale
from .phases import mixing_layer
from scipy.optimize import minimize_scalar

@register_lengthscale("Lc", phases=("cold",),
                    label=r'$L_{\mathrm{c}}$',
                    description= "Cold gas length")
def Lc(L_c):
    """Size of the cold structure, L_c [cm]."""
    return L_c

@register_lengthscale("Lmix", phases=("mix",),
                    label=r'$L_{\mathrm{c}}$',
                    description= "Cold gas length")
def L_mix(L_c):
    """Thickness of the mixing layer, 0.1 L_c [cm]."""
    return 0.1*L_c

@register_lengthscale("L_jeans", phases=("cold",),
                    label=r'$L_{\mathrm{SG}}$',
                    description= "Jeans length")
def L_jeans(rho, cs):
    """Jeans length, c_s / (G rho)^1/2 [cm]."""
    return cs / np.sqrt(cst.G_cgs * rho)

@register_lengthscale("L_Debye", phases=("cold","mix","hot"),
                    label=r'$\ell_{\mathrm{Debye}}$',
                    description= "Debye length")
def L_Debye(nH, T, Chi, cfg):
    """Debye length [cm]."""
    X = cfg.X
    nHe = (1 - X) * nH / 4 / X
    n = nH + nHe
    return np.sqrt(cst.eps0_cgs*T/n*cst.kb_cgs)/cst.e_cgs

@register_lengthscale("L_Field", phases=("cold","mix",),
                    label=r'$\ell_{\mathrm{Fi}}$',
                    description= "Field length")
def L_Field(nH, T, Chi, cfg, phase_name):
    """
    Field length of the mixing layer, saturated form (paper Eq. 35) [cm].
    The mixing layer is rebuilt from the given phase (mixing_layer): same value from any phase.
    """
    ml = mixing_layer(phase_name, nH, T, Chi, cfg)

    # Cooling time in the mixing layer
    lnet_mix = cool.interpolate_Lnet(np.log10(ml.T), np.log10(ml.nH),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE)
    cooling_rate = -lnet_mix * ml.nH**2
    e_0 = ml.T * ml.n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    tcool_mix = e_0 / cooling_rate

    # conductivity (classical Spitzer)
    cond_class = conductivity_class(ml.T, ml.nH, cfg)

    # Free streaming flux
    vthe_mix = np.sqrt(8./np.pi*cst.kb_cgs*ml.T/cst.me_cgs)
    q_fs = ml.ne*cst.me_cgs*(vthe_mix**3)
    # Saturated flux:
    q_sat = q_fs * cfg.get('f_sat')

    # Field length
    dT = ml.T_hot - ml.T_cold
    A = cond_class*dT/q_sat
    cp = cst.kb_cgs / ((cst.gamma_cgs-1)*ml.m0)
    B = 4.*cond_class*tcool_mix / ml.rho / cp * cfg.get('eps_cond')

    L_Fi = 0.5*np.sqrt((A**2) + B) - 0.5*A

    return L_Fi

@register_lengthscale("L_mfp_HD", phases=("cold","mix","hot"),
                    label=r'$\lambda_{\mathrm{mfp,HD}}$',
                    description= "Hydrodynamical mean-free-path")
def L_mfp_HD(nH, T, Chi, cfg):
    """Hard-sphere (neutral) mean free path, with the Bohr radius as cross-section [cm]."""
    X = cfg.X
    nHe = (1 - X) * nH / 4 / X
    n = nH + nHe
    P = n * cst.kb_cgs* T
    return cst.kb_cgs*T*Chi / (np.sqrt(2)*np.pi*(cst.d_bohr_cgs**2) * P)


@register_lengthscale("L_mfpe", phases=("cold","mix","hot"),
                    label=r'$\lambda_{\mathrm{mfp,e}}$',
                    description= "Electron Coulomb mean-free-path")
def L_mfpe(nH, T, cfg):
    """Electron Coulomb mean free path [cm] (fully ionised gas)."""
    X = cfg.X
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    Z = ne/ni
    lmfpe = ( (3**1.5) / (4*np.sqrt(2.*np.pi)) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*(cst.e_cgs**4)*ne*Z) )
    return lmfpe

@register_lengthscale("L_mfpi", phases=("cold","mix","hot"),
                    label=r'$\lambda_{\mathrm{mfp,i}}$',
                    description= "Ion Coulomb mean-free-path")
def L_mfpi(nH, T, cfg):
    """Ion Coulomb mean free path [cm] (fully ionised gas)."""
    X = cfg.X
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    Z = ne/ni
    lmfpi = ( 3/(4*np.sqrt(np.pi)) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*((Z*cst.e_cgs)**4)*ni) )
    return lmfpi

@register_lengthscale("L_mfpie", phases=("cold","mix","hot"),
                    label=r'$\lambda_{\mathrm{mfp,ie}}$',
                    description= "Electron-ion mean-free-path")
def L_mfpie(nH, T, cfg):
    """Electron-ion Coulomb mean free path [cm] (fully ionised gas), used for Kn."""
    X = cfg.X
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    Z = ne/ni
    lmfpie = ( (3) / (2.*np.pi) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*(cst.e_cgs**4)*ne*Z) )
    return lmfpie


@register_lengthscale("L_St", phases=("cold",),
                    label=r'$\ell_{\mathrm{St}}$',
                    description= "Stromgren length")
def L_St(nH,T,cfg,L_c,type_rec='B'):
    """Stromgren length, Fq / (n_H^2 alpha_H) [cm], with alpha_H at T = 10^4.6 K."""
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    return cfg.get('Fq') / ((nH**2)*alpha)

@register_lengthscale("L_Sti", phases=("cold",),
                    label=r'$\ell_{\mathrm{St,i}}$',
                    description= "Ionised Stromgren length")
def L_Sti(nH,T,cfg,L_c,type_rec='B'):
    """Stromgren length of the ionised layer, L_St (2 T_i / T)^2 [cm], T_i = 10^4.6 K."""
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    delta2 = np.square(2.*Ti_/T)
    
    return cfg.get('Fq') / ((nH**2)*alpha)*delta2

@register_lengthscale("L_cool", phases=("mix","hot"),
                    label=r'$\ell_{\mathrm{cool}}$',
                    description= "Cooling length")
def L_cool(n, nH, T,cs,cfg):
    """Cooling length, c_s t_cool [cm]."""
    
    lnet = cool.interpolate_Lnet(np.log10(T), np.log10(nH),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE)
    cooling_rate = -lnet * nH**2
    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    tcool = e_0 / cooling_rate    
    return tcool*cs


@register_lengthscale("L_shatter", phases=("cold",),
                    label=r'$\ell_{\mathrm{shatter}}$',
                    description= "Shattering length")
def L_shatter(nH, T, Chi, cfg):
    """
    Shattering length: minimum of c_s t_cool along the isobar between T_c and T_h [cm],
    fully ionised gas, adiabatic sound speed. Vectorised (cooling_utils.isobaric_minimum).
    """
    return cool.isobaric_minimum(nH, T, T * Chi, cfg, quantity="l_cool")

@register_lengthscale("L_crit", phases=("cold","hot"),
                    label=r'$\ell_{\mathrm{crit}}$',
                    description= "Critical length")
def L_crit(n, nH, T, m0,cs, Chi,cfg,Mach,phase_name):
    """
    Critical length, v_sh t_cool [cm], with v_sh = M c_s,hot.
    cold: t_cool of the mixing layer (Da = L_c / l_crit,cold); hot: t_cool of the hot phase (Da_hot).
    """
    if phase_name == "cold":
        # Mixing layer and hot phase rebuilt from the cold phase (as in build_phases,
        # so t_cool and c_s match t_cool_mix and t_adv_hot)
        ml = mixing_layer(phase_name, nH, T, Chi, cfg)
        v_sh = Mach * ml.cs_hot
        T_val, nH_val, n_val = ml.T, ml.nH, ml.n
    if phase_name == "hot":
        v_sh = Mach * cs
        T_val, nH_val, n_val = T, nH, n
    
    lnet = cool.interpolate_Lnet(np.log10(T_val), np.log10(nH_val),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE)
    cooling_rate_mix = -lnet * nH_val**2
    e_0 = T_val * n_val * cst.kb_cgs / (cst.gamma_cgs - 1.)
    
    tcool = e_0 / cooling_rate_mix

    return tcool*v_sh

@register_lengthscale("L_nu", phases=("cold","mix","hot"),
                    label=r'$\ell_{\mathrm{\nu}}$',
                    description= "Viscous length")
def L_nu(T,rho,nH,L_c,Chi,Mach,cs,cfg,phase_name):
    """
    Viscous length, nu / v_sh [cm] (Re = L / l_nu): Braginskii viscosity, saturated over
    min(l_Fi, L_c), times eps_cond (Hopkins 2020, MNRAS 492, 3465).
    """
    nHe = (1-cfg.X)*nH/4/cfg.X
    ni = nH + nHe
    
    mi = cst.mp_cgs*(nH+4.*nHe)/ni
    
    # Dynamical classical viscosity
    nu_class = viscosity_class(T,nH,cfg) #nu_0*(T**2.5)
    
    # Dynamical saturated viscosity
    
    if phase_name == "hot":
        cs_hot = cs
    else:
        cs_hot = mixing_layer(phase_name, nH, T, Chi, cfg).cs_hot
    v_sh = Mach * cs_hot
    
    # ions thermal velocity
    vthi = np.sqrt(cst.kb_cgs*T/mi)
    
    l_Fi = L_Field(nH, T, Chi, cfg, phase_name)
    # Gradient scale limited to the cold-structure size
    l_Fi = np.minimum(l_Fi, L_c)
    
    
    # Dynamical saturated viscosity
    #nu_sat = ni*cst.kb_cgs*T / vthi * l_Fi
    nu_sat = ni*mi* vthi * l_Fi
    
    # Effective dynamical viscosity (harmonic average order 1)
    #nu_eff =  nu_sat*(1. - np.exp(-nu_class/nu_sat)) 
    n = 1
    nu_eff = np.power(np.power(nu_class,-n)+np.power(nu_sat,-n),-1/n) 
    
    # Effective kinematic viscosity
    nu_kin = nu_eff / rho * cfg.get('eps_cond')
    
    return nu_kin/v_sh

@register_lengthscale("L_CCA", phases=("hot"),
                    label=r'$\ell_{\mathrm{CCA}}$',
                    description= "Chaotic Cold Accretion length")
def L_CCA(n, nH, T,Mach, cs,cfg):
    """Chaotic-cold-accretion length, ((M c_s t_cool / 2 pi)^3 / L_inj)^1/2 [cm]."""
    
    lnet = cool.interpolate_Lnet(np.log10(T), np.log10(nH),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE)
    cooling_rate = -lnet * nH**2
    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    tcool = e_0 / cooling_rate
    l_cca = np.sqrt( np.power(Mach*tcool*cs/(2.*np.pi),3) / cfg.L_inj )
    return l_cca

@register_lengthscale("L_Ohm", phases=("cold","mix","hot"),
                    label=r'$\ell_{\mathrm{O}}$',
                    description= "Ohmic diffusion length")
def L_Ohm(n, ne, nH, T, Chi, Mach, cs, cfg, phase_name):
    """Ohmic diffusion length, eta_O / v_sh [cm]."""
    sig_e = 8.28*1e-9*np.sqrt(T/100.)
    eta_O = (cst.c_light_cgs**2)*cst.me_cgs/(4.*np.pi) /(cst.e_cgs**2) * n/ne * sig_e
    
    # Shear velocity: Mach times the hot-phase sound speed (as in build_phases)
    cs_hot = cs if phase_name == "hot" else mixing_layer(phase_name, nH, T, Chi, cfg).cs_hot
    v_sh = Mach * cs_hot
    
    l_O = eta_O / v_sh
    return l_O

@register_lengthscale("L_Amb", phases=("cold"),
                    label=r'$\ell_{\mathrm{A}}$',
                    description= "Ambipolar diffusion length")
def L_Amb(B, rho, nH, T, phase_name, cs, Mach, Chi, cfg):
    """Ambipolar diffusion length, eta_A / v_sh [cm] (Moreno-Insertis et al. 2022, A&A 662, A42)."""
    sig_i = 1.3*(1e-9)
    nHe = (1-cfg.X)*nH/4/cfg.X
    m_all = cst.mp_cgs*nH + cst.mp_cgs*4*nHe
    gi = sig_i /m_all
    eta_A = B*B/cst.mu0_cgs / gi /rho/rho
    # Shear velocity: Mach times the hot-phase sound speed (as in build_phases)
    cs_hot = cs if phase_name == "hot" else mixing_layer(phase_name, nH, T, Chi, cfg).cs_hot
    v_sh = Mach * cs_hot
    return eta_A / v_sh




## TEST functions
@register_lengthscale("L_shatter2", phases=("cold",),
                    label=r'$\ell_{\mathrm{shatter}}$',
                    description= "Shattering length (legacy)")
def L_shatter2(nH, T, Chi, cfg):
    """
    Legacy scipy version of L_shatter, kept for comparison (skipped when cfg.Fast_calc).
    Isothermal sound speed and range T_c to T_mix on profiles (L_shatter: adiabatic,
    T_c to T_h, hence 1.29 times larger); one common range for all pixels on 2D maps.
    """
    nH, T, Chi = np.broadcast_arrays(nH, T, Chi)
    # Inputs are the cold-phase quantities.
    nH_c = nH.copy()
    Tcold = T.copy()
    Thot = Tcold * Chi
    T_up = Tcold * np.power(Chi,1/2)
    
    def minimum_isobaric_cooling_length(nH_cold, T_cold, T_hot):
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

            lnet = float(cool.interpolate_Lnet(np.log10(T_value),np.log10(nH_value),z=cfg.z,Z=cfg.Zmetal,CIE=cfg.CIE,T_CIE=cfg.T_CIE))
            cooling_rate = -lnet * nH_value**2
            if cooling_rate <= 0.0 or not np.isfinite(cooling_rate):
                return np.inf

            thermal_energy = T_value * n_total * cst.kb_cgs / (cst.gamma_cgs - 1.0)
            t_cool = thermal_energy / cooling_rate
            
            P = n_total*cst.kb_cgs*T_value
            rho = cst.mp_cgs*(nH_value + 4.*nHe)
            cs = np.sqrt(P/rho)
            
            l_cool = t_cool * cs

            return l_cool if np.isfinite(l_cool) else np.inf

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
            result[index] = minimum_isobaric_cooling_length(
                nH_c[index], Tcold[index], T_up[index],)
        return result

    # 2D-map compatibility mode:
    # retain one common temperature interval and reuse unique densities.
    Tcold_global = np.mean(Tcold)
    Thot_global = np.min(Thot)

    nH_c_unique, inverse = np.unique(nH_c.ravel(), return_inverse=True)
    result_unique = np.empty(nH_c_unique.size, dtype=float)

    for index, nH_cold in enumerate(nH_c_unique):
        result_unique[index] = minimum_isobaric_cooling_length(
            nH_cold, Tcold_global, Thot_global)

    return result_unique[inverse].reshape(nH_c.shape)