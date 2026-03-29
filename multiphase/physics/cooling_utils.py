import numpy as np
from scipy.interpolate import RegularGridInterpolator
from importlib.resources import files

def load_cooling_table(filename):
    data_path = files("multiphase.cooling_dat") / filename
    return np.genfromtxt(data_path, delimiter=',')


def load_coolrates_net(): 
    T_file = r"npCoolHeat_Cloudy_logT.dat"
    T_map = load_cooling_table(T_file)
    
    d_file = r"npCoolHeat_Cloudy_logd.dat"
    d_map = load_cooling_table(d_file)
    
    Lnets = np.empty((2,np.size(d_map[:,0]),np.size(d_map[0,:])))
    
    Z01_file = r"npCoolHeat_Cloudy_Z10.dat"
    Lnets[0,:,:] =  load_cooling_table(Z01_file)
    Z015_file = r"npCoolHeat_Cloudy_Z15.dat"
    Lnets[1,:,:] =  load_cooling_table(Z015_file)
    
    L_net ={}
    L_net["dens"] =d_map
    L_net["temp"] =T_map
    L_net["Z"] ={}
    L_net["Z"]["Z_vals"] = np.array((0.1,10.**(-1.5)))     # in Z_sol
    L_net["Z"]["Lnet_vals"] = Lnets
    return L_net

def interpolate_Lnet(T_vals, d_vals,Z="cgm"):
    """
    Performs 2D interpolation on Lnet given T_map and d_map.

    Parameters:
    - T_vals (1D array): Array of temperature values where interpolation is needed.
    - d_vals (1D array): Array of density values where interpolation is needed.

    Returns:
    - Lnet_interp (1D array): Interpolated Lnet values at (T_vals, d_vals).
    """
    L_nets = load_coolrates_net()
    # Extract unique values of T and d from the structured grid
    lT_map = L_nets["temp"]
    ld_map = L_nets["dens"]
    lT_unique = lT_map[:,0]
    ld_unique = ld_map[0,:]
    L_net = L_nets["Z"]["Lnet_vals"]
    L_net_cgm = L_net[1,:,:] #/ ((10**d_map)**2)
    lL_net_cgm = np.log10(np.absolute(L_net[1,:,:])) #/ ((10**d_map)**2)
    if (Z=="stream"): 
        lL_net_cgm = np.log10(np.absolute(L_net[0,:,:])) #/  ((10**d_map)**2)
        L_net_cgm = L_net[0,:,:] #/ ((10**d_map)**2)

    # Create interpolator function
    linterpolator = RegularGridInterpolator((lT_unique, ld_unique), lL_net_cgm, bounds_error=False, fill_value=None)
    interpolator  = RegularGridInterpolator((lT_unique, ld_unique), L_net_cgm, bounds_error=False, fill_value=None)

    # Prepare input points for interpolation
    points = np.array([T_vals, d_vals]).T  # Pair (d, T) values correctly

    # Perform interpolation
    Lnet_interp  = interpolator(points)
    lLnet_interp = np.sign(Lnet_interp)*np.power(10,linterpolator(points))

    return lLnet_interp

