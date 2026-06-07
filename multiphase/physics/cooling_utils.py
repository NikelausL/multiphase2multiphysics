import numpy as np
from scipy.interpolate import RegularGridInterpolator
from importlib.resources import files
import h5py

def load_cooling_table(filename):
    data_path = files("multiphase.cooling_dat") / filename
    return np.genfromtxt(data_path, delimiter=',')

def load_cooling_h5(filename):
    data_path = files("multiphase.cooling_dat") / filename
    return h5py.File(data_path, "r")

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

def interpolate_Lnet_old(T_vals, d_vals,Z="cgm"):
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

# ========================================================================================
# Interpolation of net cooling rates for a given arrays of T and d  
# ========================================================================================
def interpolate_Lnet(log_T_vals, log_d_vals, z=2, Z=0.1):
    """
    Performs 2D interpolation on Lnet given T_map and d_map.
    Parameters:
    - T_vals (1D array): Array of temperature values where interpolation is needed.
    - d_vals (1D array): Array of density values where interpolation is needed.
    Returns:
    - Lnet_interp (1D array): Interpolated Lnet values at (T_vals, d_vals).
    """
    f = load_cooling_h5(r"cooling_heating_table.h5")
    z_grid = f['z'][:]
    log_Z_grid = f['Z'][:]
    T_grid = f['T'][:]
    log_T_grid = np.log10(T_grid)
    log_nH_grid = f['nH'][:]
    nH_grid = 10**log_nH_grid
    
    # Cooling and heating rates normalised by their nH^2
    # with shape len(nH), len(Z), len(z), len(T)
    L_cool_grid = f["cooling"][:, :, :, :] / (nH_grid[:,None,None,None]**2)
    H_heat_grid = f["heating"][:, :, :, :]/ (nH_grid[:,None,None,None]**2)
    
    # Create interpolator functions
    interpolator_cool = RegularGridInterpolator(
        (log_nH_grid, log_Z_grid, z_grid, log_T_grid), L_cool_grid, bounds_error=False, fill_value=None)
    interpolator_heat = RegularGridInterpolator(
        (log_nH_grid, log_Z_grid, z_grid, log_T_grid), H_heat_grid, bounds_error=False, fill_value=None)
    
    # Prepare input points for interpolation
    z_vals = np.ones(np.shape(log_T_vals))*z
    log_Z_vals = np.ones(np.shape(log_T_vals))*np.log10(Z)
    points = np.array([log_d_vals,log_Z_vals,z_vals,log_T_vals]).T  # Pair (log_d, logZ, z, T)
    
    # Perform interpolation
    L_cool_interp = interpolator_cool(points)
    
    # Perform interpolation
    L_heat_interp = interpolator_heat(points)
    
    L_net_interp = L_heat_interp-L_cool_interp
    
    return L_net_interp

