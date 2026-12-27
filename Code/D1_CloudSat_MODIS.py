"""
Collocate CloudSat profiles with Aqua MODIS observations.

Match profiles to MODIS pixels by acquisition time and distance. Extract
cross-track strips and split them into segments of consecutive MODIS rows.
Each NetCDF file contains the CloudSat profiles, MODIS radiances, cloud
properties, viewing and solar geometry, and pixel coordinates for one segment.

Set the input and output paths below before running this script. The main
program processes each year, checks for missing matches, and estimates
normalization statistics from a subset of the training-period files.
"""
import os
import re
import glob
import pickle
import random
import datetime
import multiprocessing
import numpy as np
import xarray as xr
from tqdm import tqdm
from pyhdf.VS import *
from pyhdf.HDF import *
from pyhdf.SD import SD, SDC
from scipy.spatial import cKDTree
import M0_Utils

abspath = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

MODIS02_INDEX = {}
MODIS03_INDEX = {}
MODIS06_INDEX = {}

def get_year_from_cloudsat_path(cloudsat_rvod_path):
    base = os.path.basename(cloudsat_rvod_path)
    return int(base[:4])

def modis_date_from_filename(path):
    """Parse the acquisition time from a MODIS filename as YYYY.MM.DD.HH.MM."""
    base = os.path.basename(path)
    m = re.search(r'\.A(\d{4})(\d{3})\.(\d{2})(\d{2})\.', base)
    if m is None:
        return None
    year = int(m.group(1))
    doy = int(m.group(2))
    hour = int(m.group(3))
    minute = int(m.group(4))
    dt = datetime.datetime(year, 1, 1, hour, minute) + datetime.timedelta(days = doy - 1)
    return dt.strftime('%Y.%m.%d.%H.%M')

def build_modis_file_index(modis_loc, years, cache_path = None, use_cache = False):
    """Index the MODIS radiance, geolocation, and cloud files by acquisition time."""
    if (cache_path is not None) and use_cache and os.path.exists(cache_path):
        print(f'Loading MODIS index from cache: {cache_path}')
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        return cache['modis02_index'], cache['modis03_index'], cache['modis06_index']
    modis02_index = {}
    modis03_index = {}
    modis06_index = {}
    years = sorted(set(years))
    for year in years:
        print(f'Indexing MODIS files for year {year}')
        pattern02 = modis_loc + f'/MYD02/Day/{year}/*/MYD021KM.A{year}*.hdf'
        pattern03 = modis_loc + f'/MYD03/Day/{year}/*/MYD03.A{year}*.hdf'
        pattern06 = modis_loc + f'/MYD06/Day/{year}/*/MYD06_L2.A{year}*.hdf'
        paths02 = sorted(glob.glob(pattern02))
        paths03 = sorted(glob.glob(pattern03))
        paths06 = sorted(glob.glob(pattern06))
        print(f'  MYD02 files: {len(paths02)}')
        print(f'  MYD03 files: {len(paths03)}')
        print(f'  MYD06 files: {len(paths06)}')
        for path in paths02:
            key = modis_date_from_filename(path)
            if key is None:
                continue
            modis02_index.setdefault(key, []).append(path)
        for path in paths06:
            key = modis_date_from_filename(path)
            if key is None:
                continue
            modis06_index.setdefault(key, []).append(path)
        for path in paths03:
            key = modis_date_from_filename(path)
            if key is None:
                continue
            modis03_index.setdefault(key, []).append(path)
    print(f'MODIS02 indexed times: {len(modis02_index)}')
    print(f'MODIS03 indexed times: {len(modis03_index)}')
    print(f'MODIS06 indexed times: {len(modis06_index)}')
    return modis02_index, modis03_index, modis06_index

def init_worker_modis_index(modis02_index, modis03_index, modis06_index):
    global MODIS02_INDEX, MODIS03_INDEX, MODIS06_INDEX
    MODIS02_INDEX = modis02_index
    MODIS03_INDEX = modis03_index
    MODIS06_INDEX = modis06_index

def segment_cloudsat(lwc, iwc, ler, ier, cloudsat_lat, cloudsat_lon, profile_time, valid_idx):
    """
    Keep valid CloudSat profiles from 60 degrees south to 60 degrees north.

    Preserve the original profile indices and time offsets for collocation. The
    matched MODIS rows determine the segment boundaries later.
    """
    valid_idx = np.asarray(valid_idx, dtype = int)
    lat_mask = (cloudsat_lat >= -60) & (cloudsat_lat <= 60)
    valid_idx = valid_idx[lat_mask[valid_idx]]
    valid_idx = np.sort(valid_idx)
    if valid_idx.size == 0:
        return []
    lwc_one = lwc[:, valid_idx]
    iwc_one = iwc[:, valid_idx]
    ler_one = ler[:, valid_idx]
    ier_one = ier[:, valid_idx]
    lat_one = cloudsat_lat[valid_idx]
    lon_one = cloudsat_lon[valid_idx]
    profile_time_one = profile_time[valid_idx]
    return [{'lwc':lwc_one, 'iwc':iwc_one, 'ler':ler_one, 'ier':ier_one, 'lat':lat_one, 'lon':lon_one, 'profile_time':profile_time_one, 'cloudsat_profile_index':valid_idx}]

def read_cloudsat(cloudsat_rvod_path):
    cloudsat_year = int(os.path.basename(cloudsat_rvod_path)[:4])
    cloudsat_date_num = int(os.path.basename(cloudsat_rvod_path)[4:7])
    cloudsat_hour = int(os.path.basename(cloudsat_rvod_path)[7:9])
    cloudsat_minute = int(os.path.basename(cloudsat_rvod_path)[9:11])
    cloudsat_date = (datetime.datetime(cloudsat_year, 1, 1, cloudsat_hour, cloudsat_minute) + datetime.timedelta(days = cloudsat_date_num - 1)).strftime('%Y.%m.%d.%H.%M')
    file = HDF(cloudsat_rvod_path, SDC.READ).vstart()
    cloudsat_lat = np.array(file.attach('Latitude')[:])[:, 0]
    cloudsat_lon = np.array(file.attach('Longitude')[:])[:, 0]
    error_flag = np.array(file.attach('Error_Flag')[:])[:, 0]
    convert_lon = np.where(cloudsat_lon < 0)
    cloudsat_lon[convert_lon] = cloudsat_lon[convert_lon] + 360
    profile_time = np.array(file.attach('Profile_time')[:])[:, 0]
    file = SD(cloudsat_rvod_path, SDC.READ)
    lwc = np.array(file.select('Liq_Water_Content'))[:, ::-1].T * 1e6
    ler = (np.array(file.select('Liq_Geom_Mean_Radius'))[:, ::-1].T * np.exp(2.5 * (0.38 ** 2))) * 1e6
    cloudsat_ice_path = glob.glob(cloudsat_loc + f'/2C-ICE.P1_R05/{cloudsat_year}/{str(cloudsat_date_num).zfill(3)}/{os.path.basename(cloudsat_rvod_path)[:19]}_CS_2C-ICE_*.hdf')
    if len(cloudsat_ice_path) == 1:
        cloudsat_ice_path = cloudsat_ice_path[0]
        file = HDF(cloudsat_ice_path, SDC.READ).vstart()
        file_ice_v = HDF(cloudsat_ice_path, SDC.READ).vstart()
        ice_lat = np.array(file_ice_v.attach('Latitude')[:])[:, 0]
        ice_lon = np.array(file_ice_v.attach('Longitude')[:])[:, 0]
        ice_time = np.array(file_ice_v.attach('Profile_time')[:])[:, 0]
        ice_lon = np.where(ice_lon < 0, ice_lon + 360, ice_lon)
        if len(ice_lat) != len(cloudsat_lat):
            raise ValueError('rvod != ice: length mismatch')
        if np.nanmax(np.abs(ice_lat - cloudsat_lat)) > 1e-3:
            raise ValueError('rvod != ice: latitude mismatch')
        lon_diff = np.abs(((ice_lon - cloudsat_lon + 180) % 360) - 180)
        if np.nanmax(lon_diff) > 1e-3:
            raise ValueError('rvod != ice: longitude mismatch')
        if np.nanmax(np.abs(ice_time - profile_time)) > 1:
            raise ValueError('rvod != ice: profile_time mismatch')
        file = SD(cloudsat_ice_path, SDC.READ)
        iwc = np.array(file.select('IWC'))[:, ::-1].T * 1e3
        ier = np.array(file.select('re'))[:, ::-1].T
        lwc = lwc.astype(np.float32)
        iwc = iwc.astype(np.float32)
        ler = ler.astype(np.float32)
        ier = ier.astype(np.float32)
        lwc[np.where(lwc < 0)] = 0
        ler[np.where(ler < 0)] = 0
        mask_nan = np.where(error_flag >= 16)[0]
        lwc[:, mask_nan] = -1
        iwc[:, mask_nan] = -1
        ler[:, mask_nan] = -1
        ier[:, mask_nan] = -1
        mask_valid = ((lwc >= 0).all(axis = 0) & (iwc >= 0).all(axis = 0) & (ler >= 0).all(axis = 0) & (ier >= 0).all(axis = 0))
        valid_idx = np.where(mask_valid)[0]
        cloudsat_list = segment_cloudsat(lwc, iwc, ler, ier, cloudsat_lat, cloudsat_lon, profile_time, valid_idx)
    else:
        print(f'len cloudsat_ice_path == {len(cloudsat_ice_path)}')
        cloudsat_list = []
    return cloudsat_date, cloudsat_list

def get_saved_cloudsat_modis_paths(cloudsat_date, modis_date):
    """List saved segments for a given CloudSat and MODIS time pair."""
    save_dir = os.path.join(cloudsat_modis_loc, cloudsat_date[:-6])
    pattern = os.path.join(save_dir, f'cloudsat_{cloudsat_date}_modis_{modis_date}_*.nc')
    return sorted(glob.glob(pattern))

def cloudsat_modis_exists(cloudsat_date, modis_date):
    return len(get_saved_cloudsat_modis_paths(cloudsat_date, modis_date)) > 0

def get_modis_radiance(file, var_name):
    """
    Read a MODIS Level 1B radiance array and its validity mask.

    Check fill values and the valid range before applying the band offsets and
    scales. Return float32 radiances and a Boolean mask in (band, row, column)
    order. Invalid radiances are set to zero.
    """
    sds = file.select(var_name)
    raw = np.asarray(sds[:])
    attrs = sds.attributes()
    if raw.ndim != 3:
        raise ValueError(f'{var_name} should be 3-D, got shape={raw.shape}')
    raw_float = raw.astype(np.float32)
    valid_mask = np.isfinite(raw_float)
    fill_value = attrs.get('_FillValue', None)
    if fill_value is not None:
        valid_mask &= (raw != fill_value)
    valid_range = attrs.get('valid_range', None)
    if valid_range is not None:
        valid_min = np.asarray(valid_range[0]).item()
        valid_max = np.asarray(valid_range[1]).item()
        valid_mask &= ((raw >= valid_min) & (raw <= valid_max))
    radiance_scales = np.asarray(attrs['radiance_scales'], dtype = np.float32).reshape(raw.shape[0], 1, 1)
    radiance_offsets = np.asarray(attrs['radiance_offsets'], dtype = np.float32).reshape(raw.shape[0], 1, 1)
    radiance = (raw_float - radiance_offsets) * radiance_scales
    valid_mask &= np.isfinite(radiance)
    radiance[~valid_mask] = 0.0
    return radiance.astype(np.float32, copy = False), valid_mask

def get_modis_geo_var(file, var_name, fill_to = 0.0, return_mask = False):
    """
    Read a MYD03 field and optionally return its validity mask.

    Check the packed values before scaling
    and replace invalid pixels with fill_to.
    """
    sds = file.select(var_name)
    raw = np.asarray(sds[:])
    attrs = sds.attributes()
    raw_float = raw.astype(np.float32)
    valid_mask = np.isfinite(raw_float)
    fill_value = attrs.get('_FillValue', None)
    if fill_value is not None:
        valid_mask &= (raw != fill_value)
    valid_range = attrs.get('valid_range', None)
    if valid_range is not None:
        valid_min = np.asarray(valid_range[0]).item()
        valid_max = np.asarray(valid_range[1]).item()
        valid_mask &= ((raw >= valid_min) & (raw <= valid_max))
    scale_factor = np.asarray(attrs.get('scale_factor', 1.0), dtype = np.float32).item()
    add_offset = np.asarray(attrs.get('add_offset', 0.0), dtype = np.float32).item()
    var = (raw_float - add_offset) * scale_factor
    valid_mask &= np.isfinite(var)
    var[~valid_mask] = fill_to
    var = var.astype(np.float32, copy = False)
    if return_mask:
        return var, valid_mask
    return var

def get_modis_var_with_mask(file, var_name, fill_to = 0.0):
    """Return a scaled MODIS field and its Boolean validity mask."""
    sds = file.select(var_name)
    raw = np.asarray(sds[:], dtype = np.float64)
    attrs = sds.attributes()
    valid_mask = np.isfinite(raw)
    fill_value = attrs.get('_FillValue', None)
    if fill_value is not None:
        valid_mask &= (raw != fill_value)
    valid_range = attrs.get('valid_range', None)
    if valid_range is not None:
        valid_min = valid_range[0]
        valid_max = valid_range[1]
        valid_mask &= (raw >= valid_min) & (raw <= valid_max)
    scale_factor = np.asarray(attrs.get('scale_factor', 1.0), dtype = np.float64).item()
    add_offset = np.asarray(attrs.get('add_offset', 0.0), dtype = np.float64).item()
    var = (raw - add_offset) * scale_factor
    valid_mask &= np.isfinite(var)
    var[~valid_mask] = fill_to
    return var, valid_mask

def get_modis_var(file, var_name, fill_to = 0.0):
    """Read a scaled MODIS field, replacing invalid pixels with fill_to."""
    var, _ = get_modis_var_with_mask(file = file, var_name = var_name, fill_to = fill_to)
    return var

def combine_modis_standard_pcl(var_std, var_std_valid, var_pcl, var_pcl_valid, fill_to = 0.0):
    """
    Fill gaps in the standard field with valid partly cloudy (PCL) retrievals.

    Return the merged field, a mask of pixels filled from
    PCL, and a mask of pixels with either retrieval. Use
    fill_to where both retrievals are invalid.
    """
    var_std = np.asarray(var_std, dtype = np.float64)
    var_pcl = np.asarray(var_pcl, dtype = np.float64)
    var_std_valid = np.asarray(var_std_valid, dtype = bool)
    var_pcl_valid = np.asarray(var_pcl_valid, dtype = bool)
    if var_std.shape != var_pcl.shape:
        raise ValueError(f'Standard/PCL shape mismatch: {var_std.shape} != {var_pcl.shape}')
    if var_std_valid.shape != var_std.shape:
        raise ValueError(f'Standard mask shape mismatch: {var_std_valid.shape} != {var_std.shape}')
    if var_pcl_valid.shape != var_pcl.shape:
        raise ValueError(f'PCL mask shape mismatch: {var_pcl_valid.shape} != {var_pcl.shape}')
    use_pcl = (~var_std_valid) & var_pcl_valid
    combined_valid = var_std_valid | var_pcl_valid
    var_combined = np.full(var_std.shape, fill_to, dtype = np.float64)
    var_combined[var_std_valid] = var_std[var_std_valid]
    var_combined[use_pcl] = var_pcl[use_pcl]
    return var_combined, use_pcl, combined_valid

def read_modis(modis_02_path, modis_03_path, modis_06_path):
    file = SD(modis_02_path, SDC.READ)
    # Read 15 radiance bands on the 1 km MODIS grid.
    radiance_250, valid_250 = get_modis_radiance(file, 'EV_250_Aggr1km_RefSB')
    if radiance_250.shape[0] != 2:
        raise ValueError(f'EV_250_Aggr1km_RefSB band number should be 2, got {radiance_250.shape}')
    radiance_all = radiance_250
    radiance_500, valid_500 = get_modis_radiance(file, 'EV_500_Aggr1km_RefSB')
    if radiance_500.shape[0] != 5:
        raise ValueError(f'EV_500_Aggr1km_RefSB band number should be 5, got {radiance_500.shape}')
    # Keep bands 3, 4, 5, and 7 from the 500 m group.
    radiance_500 = radiance_500[[0, 1, 2, 4]]
    valid_500 = valid_500[[0, 1, 2, 4]]
    radiance_all = np.concatenate([radiance_all, radiance_500], axis = 0)
    radiance_emissive, valid_emissive = get_modis_radiance(file, 'EV_1KM_Emissive')
    if radiance_emissive.shape[0] != 16:
        raise ValueError(f'EV_1KM_Emissive band number should be 16, got {radiance_emissive.shape}')
    # Select emissive bands 20, 27, 29, 30, 31, 32, 33, 34, and 35.
    emissive_idx = [0, 6, 8, 9, 10, 11, 12, 13, 14]
    radiance_emissive = radiance_emissive[emissive_idx]
    valid_emissive = valid_emissive[emissive_idx]
    radiance_all = np.concatenate([radiance_all, radiance_emissive], axis = 0).astype(np.float32, copy = False)
    if radiance_all.shape[0] != 15:
        raise ValueError(f'Final MODIS radiance channel number should be 15, got {radiance_all.shape}')
    file_geo = SD(modis_03_path, SDC.READ)
    lat_high, lat_valid = get_modis_geo_var(file_geo, 'Latitude', fill_to = np.nan, return_mask = True)
    lon_high, lon_valid = get_modis_geo_var(file_geo, 'Longitude', fill_to = np.nan, return_mask = True)
    # Discard both coordinates if either one is invalid.
    geo_valid = (lat_valid & lon_valid & np.isfinite(lat_high) & np.isfinite(lon_high) & (lat_high >= -90.0) & (lat_high <= 90.0) & (lon_high >= -180.0) & (lon_high <= 180.0))
    lat_high[~geo_valid] = np.nan
    lon_high[~geo_valid] = np.nan
    lon_high = np.mod(lon_high, 360.0).astype(np.float32, copy = False)
    height = get_modis_geo_var(file_geo, 'Height')
    saz = get_modis_geo_var(file_geo, 'SensorZenith')
    saa = get_modis_geo_var(file_geo, 'SensorAzimuth')
    soz = get_modis_geo_var(file_geo, 'SolarZenith')
    soa = get_modis_geo_var(file_geo, 'SolarAzimuth')
    saa = np.mod(saa, 360.0)
    soa = np.mod(soa, 360.0)
    if lat_high.shape != radiance_all.shape[1:]:
        raise ValueError(f'MYD03 geolocation shape {lat_high.shape} != MYD02 radiance shape {radiance_all.shape[1:]}: {modis_03_path}')
    file = SD(modis_06_path, SDC.READ)
    cer_std, cer_std_valid = get_modis_var_with_mask(file, 'Cloud_Effective_Radius')
    cot_std, cot_std_valid = get_modis_var_with_mask(file, 'Cloud_Optical_Thickness')
    cwp_std, cwp_std_valid = get_modis_var_with_mask(file, 'Cloud_Water_Path')
    cer_pcl, cer_pcl_valid = get_modis_var_with_mask(file, 'Cloud_Effective_Radius_PCL')
    cot_pcl, cot_pcl_valid = get_modis_var_with_mask(file, 'Cloud_Optical_Thickness_PCL')
    cwp_pcl, cwp_pcl_valid = get_modis_var_with_mask(file, 'Cloud_Water_Path_PCL')
    # Apply the PCL fallback independently to CER, COT, and CWP.
    cer, cer_use_pcl, cer_valid = combine_modis_standard_pcl(var_std = cer_std, var_std_valid = cer_std_valid, var_pcl = cer_pcl, var_pcl_valid = cer_pcl_valid, fill_to = 0.0)
    cot, cot_use_pcl, cot_valid = combine_modis_standard_pcl(var_std = cot_std, var_std_valid = cot_std_valid, var_pcl = cot_pcl, var_pcl_valid = cot_pcl_valid, fill_to = 0.0)
    cwp, cwp_use_pcl, cwp_valid = combine_modis_standard_pcl(var_std = cwp_std, var_std_valid = cwp_std_valid, var_pcl = cwp_pcl, var_pcl_valid = cwp_pcl_valid, fill_to = 0.0)
    cth = get_modis_var(file, 'cloud_top_height_1km')
    ctp = get_modis_var(file, 'cloud_top_pressure_1km')
    cp = get_modis_var(file, 'Cloud_Phase_Infrared_1km')
    cmlf = get_modis_var(file, 'Cloud_Multi_Layer_Flag')
    return (lat_high, lon_high, radiance_all, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf)

def wrap_lon_to_ref(lon, ref):
    # Wrap longitudes around ref to keep nearby points together across the seam.
    lon = np.asarray(lon, dtype = np.float64)
    return ((lon - ref + 180.0) % 360.0) - 180.0 + ref

def stack_modis_native_cube(radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf):
    """
    Stack the native MODIS swath into a (27, row, column) array.

    The first 15 channels contain radiances. The next 12 contain
    height, sensor azimuth and zenith, solar azimuth and zenith, CER,
    COT, CWP, cloud-top height and pressure, infrared cloud phase,
    and the multilayer flag, in that order.
    """
    modis_aux = np.array([height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf])
    modis_cube = np.concatenate([radiance, modis_aux], axis = 0)
    return modis_cube

def cloudsat_modis_time_diff_minutes(profile_time, cloudsat_date, modis_date):
    """
    Return the absolute time difference in minutes for each CloudSat profile.

    Profile times are offsets in seconds from the CloudSat start time. Both
    granule timestamps use YYYY.MM.DD.HH.MM.
    """
    cloudsat_start = datetime.datetime.strptime(cloudsat_date, '%Y.%m.%d.%H.%M')
    modis_time = datetime.datetime.strptime(modis_date, '%Y.%m.%d.%H.%M')
    base_diff_seconds = (cloudsat_start - modis_time).total_seconds()
    profile_abs_diff_seconds = base_diff_seconds + np.asarray(profile_time, dtype = np.float64)
    return np.abs(profile_abs_diff_seconds) / 60.0

def get_valid_geo_mask(lat, lon):
    """Identify finite latitude and longitude pairs within the accepted ranges."""
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    return (np.isfinite(lat) & np.isfinite(lon) & (lat >= -90.0) & (lat <= 90.0) & (lon >= -180.0) & (lon <= 360.0))

def match_cloudsat_profiles_to_modis_pixels(cloudsat_lat, cloudsat_lon, profile_time, cloudsat_date, modis_date, modis_lat, modis_lon, max_time_diff_minutes = 10.0, max_match_dist_km = 1.0, source_margin_km = 80.0):
    """
    Match each eligible CloudSat profile to the nearest MODIS pixel center.

    Filter profiles by time and location, then search nearby swath pixels in
    local coordinates. Return profile indices, pixel rows and columns,
    distances in kilometers, and time differences in minutes. Return None if no
    pairs satisfy the limits.
    """
    base_modis_geo_valid = get_valid_geo_mask(modis_lat, modis_lon)
    if not np.any(base_modis_geo_valid):
        return None
    cloudsat_lat = np.asarray(cloudsat_lat, dtype = np.float64)
    cloudsat_lon = np.asarray(cloudsat_lon, dtype = np.float64)
    profile_time = np.asarray(profile_time, dtype = np.float64)
    modis_lat = np.asarray(modis_lat, dtype = np.float64)
    modis_lon = np.asarray(modis_lon, dtype = np.float64)
    nrow, ncol = modis_lat.shape
    time_diff_minutes = cloudsat_modis_time_diff_minutes(profile_time, cloudsat_date, modis_date)
    cs_time_valid = time_diff_minutes <= max_time_diff_minutes
    cs_geo_valid = (np.isfinite(cloudsat_lat) & np.isfinite(cloudsat_lon) & (cloudsat_lat >= -90.0) & (cloudsat_lat <= 90.0))
    cs_valid = cs_time_valid & cs_geo_valid
    cs_idx_all = np.where(cs_valid)[0]
    if cs_idx_all.size == 0:
        return None
    cs_lat_sel = cloudsat_lat[cs_idx_all]
    cs_lon_sel = cloudsat_lon[cs_idx_all]
    # Use a common reference longitude for both tracks.
    lon_ref = circular_lon_mean(np.concatenate([modis_lon[base_modis_geo_valid].ravel(), cs_lon_sel]))
    lat0 = np.nanmedian(cs_lat_sel)
    lon0 = circular_lon_mean(cs_lon_sel)
    modis_lon_proc = wrap_lon_to_ref(modis_lon, lon_ref)
    cs_lon_proc = wrap_lon_to_ref(cs_lon_sel, lon_ref)
    lon0_proc = wrap_lon_to_ref(np.array([lon0], dtype = np.float64), lon_ref)[0]
    lat_margin_deg = source_margin_km / 111.32
    cos_lat0 = np.cos(np.deg2rad(lat0))
    cos_lat0 = max(cos_lat0, 1e-3)
    lon_margin_deg = source_margin_km / (111.32 * cos_lat0)
    cs_lat_min = np.nanmin(cs_lat_sel) - lat_margin_deg
    cs_lat_max = np.nanmax(cs_lat_sel) + lat_margin_deg
    cs_lon_min = np.nanmin(cs_lon_proc) - lon_margin_deg
    cs_lon_max = np.nanmax(cs_lon_proc) + lon_margin_deg
    modis_geo_valid = (base_modis_geo_valid & np.isfinite(modis_lon_proc) & (modis_lat >= cs_lat_min) & (modis_lat <= cs_lat_max) & (modis_lon_proc >= cs_lon_min) & (modis_lon_proc <= cs_lon_max))
    if not np.any(modis_geo_valid):
        return None
    src_flat_idx = np.flatnonzero(modis_geo_valid.ravel())
    src_lat = modis_lat.ravel()[src_flat_idx]
    src_lon_proc = modis_lon_proc.ravel()[src_flat_idx]
    src_x = (src_lon_proc - lon0_proc) * 111.32 * np.cos(np.deg2rad(lat0))
    src_y = (src_lat - lat0) * 111.32
    src_points = np.column_stack([src_x, src_y])
    cs_x = (cs_lon_proc - lon0_proc) * 111.32 * np.cos(np.deg2rad(lat0))
    cs_y = (cs_lat_sel - lat0) * 111.32
    cs_points = np.column_stack([cs_x, cs_y])
    tree = cKDTree(src_points)
    try:
        dist_km, nn_local = tree.query(cs_points, k = 1, workers = 1)
    except TypeError:
        dist_km, nn_local = tree.query(cs_points, k = 1)
    nn_flat_idx = src_flat_idx[nn_local]
    matched_row, matched_col = np.unravel_index(nn_flat_idx, (nrow, ncol))
    dist_valid = dist_km <= max_match_dist_km
    if not np.any(dist_valid):
        return None
    cs_idx = cs_idx_all[dist_valid]
    return {'cs_idx': cs_idx.astype(np.int64), 'matched_row': matched_row[dist_valid].astype(np.int64), 'matched_col': matched_col[dist_valid].astype(np.int64), \
            'matched_dist_km': dist_km[dist_valid].astype(np.float32), 'time_diff_minutes': time_diff_minutes[cs_idx].astype(np.float32), 'nrow': nrow, 'ncol': ncol}

def map_modis_rows_to_cloudsat_profiles(profile_match, max_row_offset = 1):
    """
    Assign CloudSat profiles to MODIS rows along the track.

    When several profiles match a row, keep the closest spatial match. Fill
    gaps from the nearest matched row within max_row_offset. Retain each
    profile index, center column, row offset, distance, and time difference.
    """
    if profile_match is None:
        return None
    matched_row = np.asarray(profile_match['matched_row'], dtype = np.int64)
    matched_col = np.asarray(profile_match['matched_col'], dtype = np.int64)
    cs_idx = np.asarray(profile_match['cs_idx'], dtype = np.int64)
    matched_dist_km = np.asarray(profile_match['matched_dist_km'], dtype = np.float32)
    time_diff_minutes = np.asarray(profile_match['time_diff_minutes'], dtype = np.float32)
    if matched_row.size == 0:
        return None
    order = np.lexsort((matched_dist_km, matched_row))
    row_sorted = matched_row[order]
    unique_rows, first_pos = np.unique(row_sorted, return_index = True)
    keep = order[first_pos]
    matched_row_u = matched_row[keep]
    matched_col_u = matched_col[keep]
    cs_idx_u = cs_idx[keep]
    matched_dist_u = matched_dist_km[keep]
    time_diff_u = time_diff_minutes[keep]
    sort_idx = np.argsort(matched_row_u)
    matched_row_u = matched_row_u[sort_idx]
    matched_col_u = matched_col_u[sort_idx]
    cs_idx_u = cs_idx_u[sort_idx]
    matched_dist_u = matched_dist_u[sort_idx]
    time_diff_u = time_diff_u[sort_idx]
    target_rows = np.arange(matched_row_u.min(), matched_row_u.max() + 1, dtype = np.int64)
    pos_right = np.searchsorted(matched_row_u, target_rows, side = 'left')
    pos_left = pos_right - 1
    pos_left = np.clip(pos_left, 0, matched_row_u.size - 1)
    pos_right = np.clip(pos_right, 0, matched_row_u.size - 1)
    dist_left = np.abs(target_rows - matched_row_u[pos_left])
    dist_right = np.abs(target_rows - matched_row_u[pos_right])
    choose_right = dist_right < dist_left
    nearest_pos = np.where(choose_right, pos_right, pos_left)
    nearest_row = matched_row_u[nearest_pos]
    row_offset = target_rows - nearest_row
    valid = np.abs(row_offset) <= max_row_offset
    if not np.any(valid):
        return None
    nearest_pos = nearest_pos[valid]
    target_rows = target_rows[valid]
    row_offset = row_offset[valid]
    return {'modis_row': target_rows.astype(np.int64), 'cs_idx': cs_idx_u[nearest_pos].astype(np.int64), \
            'center_col': matched_col_u[nearest_pos].astype(np.int64), 'matched_row': matched_row_u[nearest_pos].astype(np.int64), \
            'row_offset': row_offset.astype(np.int64), 'matched_dist_km': matched_dist_u[nearest_pos].astype(np.float32), 'time_diff_minutes': time_diff_u[nearest_pos].astype(np.float32)}

def extract_native_modis_strips(row_map, modis_cube, modis_lat, modis_lon, cloudsat_lat, cloudsat_lon, lwc, iwc, ler, ier, width = 128):
    """
    Extract a cross-track strip centered on each matched column.

    Require the full width and valid coordinates throughout each strip. Return
    MODIS data in (channel, point, width) order, coordinates in (point, width)
    order, and CloudSat variables in (point, height) order.
    """
    if row_map is None:
        return None
    modis_cube = np.asarray(modis_cube)
    nchan, nrow, ncol = modis_cube.shape
    modis_row = np.asarray(row_map['modis_row'], dtype = np.int64)
    center_col = np.asarray(row_map['center_col'], dtype = np.int64)
    cs_idx = np.asarray(row_map['cs_idx'], dtype = np.int64)
    offsets = np.arange(width, dtype = np.int64) - width // 2
    rows = np.repeat(modis_row[:, None], width, axis = 1)
    cols = center_col[:, None] + offsets[None, :]
    valid_edge = ((modis_row >= 0) & (modis_row < nrow) & (cols.min(axis = 1) >= 0) & (cols.max(axis = 1) < ncol))
    if not np.any(valid_edge):
        return None
    rows = rows[valid_edge]
    cols = cols[valid_edge]
    modis_row = modis_row[valid_edge]
    center_col = center_col[valid_edge]
    cs_idx = cs_idx[valid_edge]
    row_map_filtered = {}
    for key, value in row_map.items():
        value = np.asarray(value)
        if value.shape[0] == valid_edge.shape[0]:
            row_map_filtered[key] = value[valid_edge]
        else:
            row_map_filtered[key] = value
    modis_list = modis_cube[:, rows, cols]
    modis_lat_seg = modis_lat[rows, cols]
    modis_lon_seg = modis_lon[rows, cols]
    # Require valid coordinates across the full strip.
    geo_valid_seg = get_valid_geo_mask(modis_lat_seg, modis_lon_seg)
    finite_point = (np.all(np.isfinite(modis_list), axis = (0, 2)) & np.all(geo_valid_seg, axis = 1))
    if not np.any(finite_point):
        return None
    modis_list = modis_list[:, finite_point, :]
    modis_lat_seg = modis_lat_seg[finite_point]
    modis_lon_seg = modis_lon_seg[finite_point]
    modis_row = modis_row[finite_point]
    center_col = center_col[finite_point]
    cs_idx = cs_idx[finite_point]
    for key, value in row_map_filtered.items():
        value = np.asarray(value)
        if value.shape[0] == finite_point.shape[0]:
            row_map_filtered[key] = value[finite_point]
    lwc_seg = lwc[:, cs_idx].T
    iwc_seg = iwc[:, cs_idx].T
    ler_seg = ler[:, cs_idx].T
    ier_seg = ier[:, cs_idx].T
    cloudsat_lat_seg = cloudsat_lat[cs_idx]
    cloudsat_lon_seg = cloudsat_lon[cs_idx]
    return {'modis_list':modis_list, 'modis_lat':modis_lat_seg, 'modis_lon':modis_lon_seg, \
            'lwc':lwc_seg, 'iwc':iwc_seg, 'ler':ler_seg, 'ier':ier_seg, 'cloudsat_lat':cloudsat_lat_seg, 'cloudsat_lon':cloudsat_lon_seg, \
            'modis_row':modis_row, 'center_col':center_col, 'cs_idx':cs_idx, 'row_map':row_map_filtered}

def split_native_match_by_continuous_rows(match_data, min_point = 256):
    """Split at gaps in MODIS rows and keep runs with at least min_point rows."""
    if match_data is None:
        return []
    modis_row = np.asarray(match_data['modis_row'], dtype = np.int64)
    if modis_row.size == 0:
        return []
    order = np.argsort(modis_row)
    def reorder_point_array(arr, point_axis = 0):
        arr = np.asarray(arr)
        if point_axis == 0:
            return arr[order]
        elif point_axis == 1:
            return arr[:, order, :]
        else:
            raise ValueError('Unsupported point_axis')
    sorted_data = {'modis_list':reorder_point_array(match_data['modis_list'], point_axis = 1), \
                   'modis_lat':reorder_point_array(match_data['modis_lat'], point_axis = 0), 'modis_lon':reorder_point_array(match_data['modis_lon'], point_axis = 0), \
                   'lwc':reorder_point_array(match_data['lwc'], point_axis = 0), 'iwc':reorder_point_array(match_data['iwc'], point_axis = 0), \
                   'ler':reorder_point_array(match_data['ler'], point_axis = 0), 'ier':reorder_point_array(match_data['ier'], point_axis = 0), \
                   'cloudsat_lat':reorder_point_array(match_data['cloudsat_lat'], point_axis = 0), 'cloudsat_lon':reorder_point_array(match_data['cloudsat_lon'], point_axis = 0), \
                   'modis_row':match_data['modis_row'][order], 'center_col':match_data['center_col'][order], 'cs_idx':match_data['cs_idx'][order]}
    if 'row_map' in match_data:
        sorted_row_map = {}
        for key, value in match_data['row_map'].items():
            value = np.asarray(value)
            if value.shape[0] == order.shape[0]:
                sorted_row_map[key] = value[order]
            else:
                sorted_row_map[key] = value
        sorted_data['row_map'] = sorted_row_map
    rows = sorted_data['modis_row']
    break_idx = np.where(np.diff(rows) != 1)[0]
    starts = np.concatenate(([0], break_idx + 1))
    ends = np.concatenate((break_idx + 1, [rows.size]))
    segments = []
    for start, end in zip(starts, ends):
        if end - start < min_point:
            continue
        seg = {'modis_list':sorted_data['modis_list'][:, start:end, :], \
               'modis_lat':sorted_data['modis_lat'][start:end],'modis_lon':sorted_data['modis_lon'][start:end], \
               'lwc':sorted_data['lwc'][start:end], 'iwc':sorted_data['iwc'][start:end], \
               'ler':sorted_data['ler'][start:end], 'ier':sorted_data['ier'][start:end], \
               'cloudsat_lat':sorted_data['cloudsat_lat'][start:end], 'cloudsat_lon':sorted_data['cloudsat_lon'][start:end], \
               'modis_row':sorted_data['modis_row'][start:end], 'center_col':sorted_data['center_col'][start:end], 'cs_idx':sorted_data['cs_idx'][start:end]}
        if 'row_map' in sorted_data:
            seg_row_map = {}
            for key, value in sorted_data['row_map'].items():
                value = np.asarray(value)
                if value.shape[0] == rows.size:
                    seg_row_map[key] = value[start:end]
                else:
                    seg_row_map[key] = value
            seg['row_map'] = seg_row_map
        segments.append(seg)
    return segments

def print_native_match_stats(prefix, profile_match, row_map, segments):
    """Report the matching statistics for one MODIS swath."""
    if profile_match is None:
        print(f'{prefix}: no valid CloudSat profile matched to MODIS pixels')
        return
    matched_dist = np.asarray(profile_match['matched_dist_km'])
    matched_row = np.asarray(profile_match['matched_row'])
    cs_idx = np.asarray(profile_match['cs_idx'])
    if matched_dist.size == 0:
        print(f'{prefix}: empty profile match')
        return
    if row_map is None:
        print(f'{prefix}: profiles={cs_idx.size}, dist_median={np.nanmedian(matched_dist):.3f} km, dist_p95={np.nanpercentile(matched_dist, 95):.3f} km, no valid MODIS rows')
        return
    row_cs_idx = np.asarray(row_map['cs_idx'])
    duplicate_ratio = 1.0 - (np.unique(row_cs_idx).size / max(row_cs_idx.size, 1))
    n_segments = len(segments)
    n_saved_points = sum(seg['modis_list'].shape[1] for seg in segments)
    print(f'{prefix}: profiles={cs_idx.size}, unique_rows={np.unique(matched_row).size}, rows={row_cs_idx.size}, segments={n_segments}, points={n_saved_points}, dist={np.nanmedian(matched_dist):.3f} km, ratio={duplicate_ratio:.3f}')

def match_cloudsat_modis_native_swath(cloudsat_seg, cloudsat_date, modis_date, modis_lat, modis_lon, modis_cube, \
                                      width = 128, min_point = 256, max_time_diff_minutes = 10.0, max_match_dist_km = 1.0, max_row_offset = 1, source_margin_km = 80.0, print_stats = True, prefix = ''):
    """
    Match a CloudSat track segment to a MODIS
    swath and extract continuous strips.

    Each segment pairs a sequence of native MODIS rows with the corresponding
    CloudSat profiles. The default strip width is 128 pixels and the minimum
    segment length is 256 rows.
    """
    cloudsat_lat = cloudsat_seg['lat']
    cloudsat_lon = cloudsat_seg['lon']
    profile_time = cloudsat_seg['profile_time']
    lwc = cloudsat_seg['lwc']
    iwc = cloudsat_seg['iwc']
    ler = cloudsat_seg['ler']
    ier = cloudsat_seg['ier']
    profile_match = match_cloudsat_profiles_to_modis_pixels(cloudsat_lat = cloudsat_lat, cloudsat_lon = cloudsat_lon, profile_time = profile_time, cloudsat_date = cloudsat_date, \
                                                            modis_date = modis_date, modis_lat = modis_lat, modis_lon = modis_lon, max_time_diff_minutes = max_time_diff_minutes, \
                                                            max_match_dist_km = max_match_dist_km, source_margin_km = source_margin_km)
    row_map = map_modis_rows_to_cloudsat_profiles(profile_match, max_row_offset = max_row_offset)
    match_data = extract_native_modis_strips(row_map = row_map, modis_cube = modis_cube, modis_lat = modis_lat, modis_lon = modis_lon, cloudsat_lat = cloudsat_lat, cloudsat_lon = cloudsat_lon, lwc = lwc, iwc = iwc, ler = ler, ier = ier, width = width)
    segments = split_native_match_by_continuous_rows(match_data, min_point = min_point)
    if print_stats:
        print_native_match_stats(prefix = prefix, profile_match = profile_match, row_map = row_map, segments = segments)
    return segments

def circular_lon_mean(lon):
    """Return the circular mean longitude in degrees on the interval [0, 360)."""
    lon = np.asarray(lon, dtype = np.float64)
    lon = lon[np.isfinite(lon)]
    if lon.size == 0:
        return 0.0
    rad = np.deg2rad(lon)
    mean_rad = np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad)))
    return np.mod(np.rad2deg(mean_rad), 360.0)

def save_native_cloudsat_modis_segment(seg, save_dir, cloudsat_date, modis_date, seg_num):
    """Write the matched MODIS strip and CloudSat profiles to one NetCDF file."""
    os.makedirs(save_dir, exist_ok = True)
    modis_list = np.asarray(seg['modis_list']).astype(np.float32)
    lwc_seg = np.asarray(seg['lwc']).astype(np.float32)
    iwc_seg = np.asarray(seg['iwc']).astype(np.float32)
    ler_seg = np.asarray(seg['ler']).astype(np.float32)
    ier_seg = np.asarray(seg['ier']).astype(np.float32)
    cloudsat_lat_seg = np.asarray(seg['cloudsat_lat']).astype(np.float32)
    cloudsat_lon_seg = np.asarray(seg['cloudsat_lon']).astype(np.float32)
    modis_lat_seg = np.asarray(seg['modis_lat']).astype(np.float32)
    modis_lon_seg = np.asarray(seg['modis_lon']).astype(np.float32)
    if modis_list.shape[0] != 27:
        raise ValueError(f'modis_list channel should be 27, got {modis_list.shape}')
    if modis_list.shape[1] != lwc_seg.shape[0]:
        raise ValueError(f'point mismatch: modis_list {modis_list.shape}, lwc {lwc_seg.shape}')
    if modis_list.shape[2] != 128:
        raise ValueError(f'width should be 128, got {modis_list.shape[2]}')
    data = xr.Dataset({
        'lwc':(('point', 'cloudsat_height'), lwc_seg),
        'iwc':(('point', 'cloudsat_height'), iwc_seg),
        'ler':(('point', 'cloudsat_height'), ler_seg),
        'ier':(('point', 'cloudsat_height'), ier_seg),
        'cloudsat_lat':('point', cloudsat_lat_seg),
        'cloudsat_lon':('point', cloudsat_lon_seg),
        'radiance':(('channel', 'point', 'width'), modis_list[:15]),
        'height':(('point', 'width'), modis_list[15]),
        'saa':(('point', 'width'), modis_list[16]),
        'saz':(('point', 'width'), modis_list[17]),
        'soa':(('point', 'width'), modis_list[18]),
        'soz':(('point', 'width'), modis_list[19]),
        'cer':(('point', 'width'), modis_list[20]),
        'cot':(('point', 'width'), modis_list[21]),
        'cwp':(('point', 'width'), modis_list[22]),
        'cth':(('point', 'width'), modis_list[23]),
        'ctp':(('point', 'width'), modis_list[24]),
        'cp':(('point', 'width'), modis_list[25]),
        'cmlf':(('point', 'width'), modis_list[26]),
        'modis_lat':(('point', 'width'), modis_lat_seg),
        'modis_lon':(('point', 'width'), modis_lon_seg),
    }, coords = {
        'point':np.arange(lwc_seg.shape[0]),
        'cloudsat_height':np.arange(lwc_seg.shape[1]),
        'width':np.arange(modis_list.shape[2])
    })
    out_name = (f'cloudsat_{cloudsat_date}_modis_{modis_date}_lat_{int(np.nanmean(cloudsat_lat_seg))}_lon_{int(cloudsat_lon_seg[0])}_{seg_num}.nc')
    out_path = os.path.join(save_dir, out_name)
    data.to_netcdf(out_path)
    return out_path

def process_one_cloudsat_modis(cloudsat_rvod_path):
    cloudsat_date, cloudsat_list = read_cloudsat(cloudsat_rvod_path)
    if len(cloudsat_list) == 0:
        return
    # Search the next 90 minutes for granules, then compare individual profile times.
    end_time = (datetime.datetime.strptime(cloudsat_date, '%Y.%m.%d.%H.%M') + datetime.timedelta(hours = 1, minutes = 30))
    if int(cloudsat_date.split('.')[4]) < 55:
        current_time = datetime.datetime(int(cloudsat_date.split('.')[0]), int(cloudsat_date.split('.')[1]), int(cloudsat_date.split('.')[2]), int(cloudsat_date.split('.')[3]), (int(cloudsat_date.split('.')[4]) // 5 + 1) * 5)
    else:
        current_time = datetime.datetime(int(cloudsat_date.split('.')[0]), int(cloudsat_date.split('.')[1]), int(cloudsat_date.split('.')[2]), int(cloudsat_date.split('.')[3]), 0) + datetime.timedelta(hours = 1)
    modis_date_list = []
    while current_time <= end_time:
        modis_date_list.append(current_time.strftime('%Y.%m.%d.%H.%M'))
        current_time = current_time + datetime.timedelta(minutes = 5)
    for modis_date in modis_date_list:
        if cloudsat_modis_exists(cloudsat_date, modis_date):
            print(f'skip existing: cloudsat_{cloudsat_date}_modis_{modis_date}')
            continue
        modis_02_path = MODIS02_INDEX.get(modis_date, [])
        modis_03_path = MODIS03_INDEX.get(modis_date, [])
        modis_06_path = MODIS06_INDEX.get(modis_date, [])
        if not ((len(modis_02_path) == 1) and (len(modis_03_path) == 1) and (len(modis_06_path) == 1)):
            continue
        try:
            (modis_lat, modis_lon, radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf) = read_modis(modis_02_path[0], modis_03_path[0], modis_06_path[0])
        except Exception as e:
            print(f'read_modis failed: modis_{modis_date}, error={e}')
            continue
        modis_cube = stack_modis_native_cube(radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf)
        save_dir = os.path.join(cloudsat_modis_loc, cloudsat_date[:-6])
        seg_num = 1
        saved_count = 0
        for cloudsat_seg in cloudsat_list:
            prefix = f'cloudsat_{cloudsat_date}_modis_{modis_date}'
            try:
                native_segments = match_cloudsat_modis_native_swath(cloudsat_seg = cloudsat_seg, cloudsat_date = cloudsat_date, \
                                                                    modis_date = modis_date, modis_lat = modis_lat, modis_lon = modis_lon, modis_cube = modis_cube, \
                                                                    width = 128, min_point = 256, max_time_diff_minutes = 10.0, max_match_dist_km = 1.0, max_row_offset = 1, \
                                                                    source_margin_km = 80.0, print_stats = True, prefix = prefix)
            except Exception as e:
                print(f'native match failed: {prefix}, error={e}')
                continue
            if len(native_segments) == 0:
                continue
            for seg in native_segments:
                if seg['modis_list'].shape[1] < 256:
                    continue
                try:
                    out_path = save_native_cloudsat_modis_segment(seg = seg, save_dir = save_dir, cloudsat_date = cloudsat_date, modis_date = modis_date, seg_num = seg_num)
                    saved_count += 1
                    seg_num += 1
                except Exception as e:
                    print(f'save failed: {prefix}, seg={seg_num}, error={e}')
                    continue
        if saved_count > 0:
            print(f'cloudsat_{cloudsat_date}_modis_{modis_date}: saved {saved_count} segment(s)')

def process_cloudsat_modis(num_workers, year):
    cloudsat_rvod_path_list = sorted(glob.glob(cloudsat_loc + f'/2B-CWC-RVOD.P1_R05/{year}/*/*_CS_2B-CWC-RVOD_*.hdf'))
    print(f'CloudSat files: {len(cloudsat_rvod_path_list)}')
    years = sorted(set(get_year_from_cloudsat_path(p) for p in cloudsat_rvod_path_list))
    # The search window can extend into the next calendar year.
    years_for_modis = sorted(set(years + [y + 1 for y in years]))
    cache_path = os.path.join(abspath, 'Cache', 'modis_file_index.pkl')
    modis02_index, modis03_index, modis06_index = build_modis_file_index(modis_loc = modis_loc, years = years_for_modis, cache_path = cache_path, use_cache = False)
    with multiprocessing.Pool(processes = num_workers, initializer = init_worker_modis_index, initargs = (modis02_index, modis03_index, modis06_index), maxtasksperchild = 20) as pool:
        for _ in tqdm(pool.imap_unordered(process_one_cloudsat_modis, cloudsat_rvod_path_list, chunksize = 2), total = len(cloudsat_rvod_path_list)):
            pass

def build_candidate_modis_date_list(cloudsat_date):
    """
    List five-minute MODIS granule times after the CloudSat start time.

    The search starts at the next five-minute boundary and extends up to 90
    minutes after the CloudSat start time.
    """
    end_time = (datetime.datetime.strptime(cloudsat_date, '%Y.%m.%d.%H.%M') + datetime.timedelta(hours = 1, minutes = 30))
    year = int(cloudsat_date.split('.')[0])
    month = int(cloudsat_date.split('.')[1])
    day = int(cloudsat_date.split('.')[2])
    hour = int(cloudsat_date.split('.')[3])
    minute = int(cloudsat_date.split('.')[4])
    if minute < 55:
        current_time = datetime.datetime(year, month, day, hour, (minute // 5 + 1) * 5)
    else:
        current_time = datetime.datetime(year, month, day, hour, 0) + datetime.timedelta(hours = 1)
    modis_date_list = []
    while current_time <= end_time:
        modis_date_list.append(current_time.strftime('%Y.%m.%d.%H.%M'))
        current_time = current_time + datetime.timedelta(minutes = 5)
    return modis_date_list

def check_one_cloudsat_modis_missing(cloudsat_rvod_path, width = 128, min_point = 256, max_time_diff_minutes = 10.0, max_match_dist_km = 1.0, max_row_offset = 1, source_margin_km = 80.0):
    """
    Check one CloudSat file for missing output segments.

    Retry matching for time pairs without saved output. Report
    recoverable matches separately from missing inputs,
    unsuccessful matches, and processing errors.
    """
    report = {'cloudsat_path':cloudsat_rvod_path, 'cloudsat_date':None, 'saved_existing':[], 'missing_should_save':[], 'no_match':[], 'missing_modis':[], 'errors':[]}
    try:
        cloudsat_date, cloudsat_list = read_cloudsat(cloudsat_rvod_path)
        report['cloudsat_date'] = cloudsat_date
    except Exception as e:
        report['errors'].append({'modis_date':None, 'stage':'read_cloudsat', 'error':str(e)})
        return report
    if len(cloudsat_list) == 0:
        report['errors'].append({'modis_date':None, 'stage':'read_cloudsat', 'error':'empty cloudsat_list'})
        return report
    modis_date_list = build_candidate_modis_date_list(cloudsat_date)
    for modis_date in modis_date_list:
        saved_paths = get_saved_cloudsat_modis_paths(cloudsat_date, modis_date)
        if len(saved_paths) > 0:
            report['saved_existing'].append({'modis_date':modis_date, 'n_files':len(saved_paths)})
            continue
        modis_02_path = MODIS02_INDEX.get(modis_date, [])
        modis_03_path = MODIS03_INDEX.get(modis_date, [])
        modis_06_path = MODIS06_INDEX.get(modis_date, [])
        if not ((len(modis_02_path) == 1) and (len(modis_03_path) == 1) and (len(modis_06_path) == 1)):
            report['missing_modis'].append({'modis_date':modis_date, 'n_myd02':len(modis_02_path), 'n_myd03':len(modis_03_path), 'n_myd06':len(modis_06_path)})
            continue
        try:
            (modis_lat, modis_lon, radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf) = read_modis(modis_02_path[0], modis_03_path[0], modis_06_path[0])
            modis_cube = stack_modis_native_cube(radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf)
            all_segments = []
            for cloudsat_seg in cloudsat_list:
                native_segments = match_cloudsat_modis_native_swath(cloudsat_seg = cloudsat_seg, cloudsat_date = cloudsat_date, \
                                                                    modis_date = modis_date, modis_lat = modis_lat, modis_lon = modis_lon, modis_cube = modis_cube, \
                                                                    width = width, min_point = min_point, max_time_diff_minutes = max_time_diff_minutes, max_match_dist_km = max_match_dist_km, max_row_offset = max_row_offset, \
                                                                    source_margin_km = source_margin_km, print_stats = False, prefix = f'check_cloudsat_{cloudsat_date}_modis_{modis_date}')
                all_segments.extend(native_segments)
            if len(all_segments) > 0:
                n_points = sum(seg['modis_list'].shape[1] for seg in all_segments)
                report['missing_should_save'].append({'modis_date':modis_date, 'n_segments':len(all_segments), 'n_points':int(n_points)})
            else:
                report['no_match'].append({'modis_date':modis_date})
        except Exception as e:
            report['errors'].append({'modis_date':modis_date, 'stage':'read_modis_or_native_match', 'error':str(e)})
            continue
    return report

def check_one_cloudsat_modis_missing_worker(args):
    (p, width, min_point, max_time_diff_minutes, max_match_dist_km, max_row_offset, source_margin_km) = args
    return check_one_cloudsat_modis_missing(cloudsat_rvod_path = p, width = width, min_point = min_point, \
                                            max_time_diff_minutes = max_time_diff_minutes, max_match_dist_km = max_match_dist_km, max_row_offset = max_row_offset, source_margin_km = source_margin_km)

def check_cloudsat_modis_missing(num_workers, year, width = 128, min_point = 256, max_time_diff_minutes = 10.0, max_match_dist_km = 1.0, max_row_offset = 1, source_margin_km = 80.0):
    """Check the selected year for missing CloudSat and MODIS matches."""
    cloudsat_rvod_path_list = sorted(glob.glob(cloudsat_loc + f'/2B-CWC-RVOD.P1_R05/{year}/*/*_CS_2B-CWC-RVOD_*.hdf'))
    print(f'CloudSat files for checking: {len(cloudsat_rvod_path_list)}')
    years = sorted(set(get_year_from_cloudsat_path(p) for p in cloudsat_rvod_path_list))
    years_for_modis = sorted(set(years + [y + 1 for y in years]))
    cache_path = os.path.join(abspath, 'Cache', 'modis_file_index.pkl')
    modis02_index, modis03_index, modis06_index = build_modis_file_index(modis_loc = modis_loc, years = years_for_modis, cache_path = cache_path, use_cache = False)
    worker_args = []
    for p in cloudsat_rvod_path_list:
        worker_args.append((p, width, min_point, max_time_diff_minutes, max_match_dist_km, max_row_offset, source_margin_km))
    reports = []
    with multiprocessing.Pool(processes = num_workers, initializer = init_worker_modis_index, initargs = (modis02_index, modis03_index, modis06_index), maxtasksperchild = 20) as pool:
        for rep in tqdm(pool.imap_unordered(check_one_cloudsat_modis_missing_worker, worker_args, chunksize = 2), total = len(worker_args)):
            reports.append(rep)
    n_missing_should_save = sum(len(r['missing_should_save']) for r in reports)
    n_saved_existing = sum(len(r['saved_existing']) for r in reports)
    n_no_match = sum(len(r['no_match']) for r in reports)
    n_missing_modis = sum(len(r['missing_modis']) for r in reports)
    n_errors = sum(len(r['errors']) for r in reports)
    print('========== Check Summary ==========')
    print(f'CloudSat files: {len(reports)}')
    print(f'existing saved pairs: {n_saved_existing}')
    print(f'no-match unsaved pairs: {n_no_match}')
    print(f'missing MODIS triplets: {n_missing_modis}')
    print(f'errors: {n_errors}')
    print(f'MISSING SHOULD SAVE: {n_missing_should_save}')
    print('===================================')

def get_cloudsat_modis_normalize():
    date_list = M0_Utils.get_date_list('2006.06.01', '2009.06.30')
    cloudsat_modis_path_list = []
    for date in date_list:
        year = date.split('.')[0]
        cloudsat_modis_path_list.extend(sorted(glob.glob(cloudsat_modis_loc + f'/{year}/{date}/cloudsat_*_modis_*_*.nc')))
    print(len(cloudsat_modis_path_list))
    seed = 42
    np.random.seed(seed)
    random.seed(seed)
    cloudsat_modis_path_list = random.sample(cloudsat_modis_path_list, len(cloudsat_modis_path_list) // 10)
    cloudsat_var_name_list = ['lwc', 'iwc', 'ler', 'ier']
    radiance_var_name = 'radiance'
    modis_cont_var_name_list = ['height', 'cer', 'cot', 'cwp', 'cth', 'ctp']
    modis_cls_var_name_list = ['cp', 'cmlf']
    def empty_stat():
        return {'mean':None, 'std':None, 'max':-np.inf, 'min':np.inf}
    def select_modis_var(var, var_name):
        var = np.asarray(var, dtype = np.float32).flatten()
        if var_name == 'height':
            # Zero elevation is valid over the ocean and low-lying land.
            var = var[np.isfinite(var)]
        else:
            var = var[np.where(var > 0)]
        return var
    # Categorical channels use the largest valid code for normalization.
    cloudsat_modis_normalize_dic = {'lwc':empty_stat(), 'iwc':empty_stat(), 'ler':empty_stat(), 'ier':empty_stat(), \
                                    'radiance':empty_stat(), 'height':empty_stat(), 'cer':empty_stat(), 'cot':empty_stat(), 'cwp':empty_stat(), 'cth':empty_stat(), 'ctp':empty_stat(), \
                                    'cp':{'mean':None, 'std':None, 'max':-np.inf, 'min':0}, 'cmlf':{'mean':None, 'std':None, 'max':-np.inf, 'min':0}}
    radiance_sum = None
    radiance_sq_sum = None
    radiance_count = 0
    cloudsat_var_dic = {v:[] for v in cloudsat_var_name_list}
    modis_var_dic = {v:[] for v in modis_cont_var_name_list}
    # Estimate means and standard deviations after the asinh transform.
    for cloudsat_modis_path in tqdm(cloudsat_modis_path_list):
        with xr.open_dataset(cloudsat_modis_path) as ds:
            for cloudsat_var_name in cloudsat_var_name_list:
                cloudsat_var = np.asarray(ds[cloudsat_var_name].values, dtype = np.float32).flatten()
                cloudsat_var = cloudsat_var[np.where(cloudsat_var > 0)]
                if len(cloudsat_var) > 0:
                    cloudsat_var = np.arcsinh(cloudsat_var)
                    cloudsat_var_dic[cloudsat_var_name].append(cloudsat_var)
            for modis_var_name in modis_cont_var_name_list:
                modis_var = select_modis_var(ds[modis_var_name].values, modis_var_name)
                if len(modis_var) > 0:
                    modis_var = np.arcsinh(modis_var)
                    modis_var_dic[modis_var_name].append(modis_var)
            for modis_cls_var_name in modis_cls_var_name_list:
                modis_cls_var = np.asarray(ds[modis_cls_var_name].values, dtype = np.float32).flatten()
                modis_cls_var = modis_cls_var[np.where(modis_cls_var > 0)]
                if len(modis_cls_var) > 0:
                    cloudsat_modis_normalize_dic[modis_cls_var_name]['max'] = max(cloudsat_modis_normalize_dic[modis_cls_var_name]['max'], np.max(modis_cls_var))
            radiance = np.asarray(ds[radiance_var_name].values, dtype = np.float32)
            radiance[np.where(radiance < 0)] = 0
            radiance = np.arcsinh(radiance)
            if radiance_sum is None:
                n_channel = radiance.shape[0]
                radiance_sum = np.zeros(n_channel, dtype = np.float64)
                radiance_sq_sum = np.zeros(n_channel, dtype = np.float64)
            radiance_sum = radiance_sum + radiance.sum(axis = (1, 2))
            radiance_sq_sum = radiance_sq_sum + (radiance ** 2).sum(axis = (1, 2))
            radiance_count = radiance_count + radiance.shape[1] * radiance.shape[2]
    radiance_mean = radiance_sum / radiance_count
    radiance_std = np.sqrt(np.maximum((radiance_sq_sum / radiance_count) - (radiance_mean ** 2), 1e-12))
    cloudsat_modis_normalize_dic['radiance']['mean'] = radiance_mean
    cloudsat_modis_normalize_dic['radiance']['std'] = radiance_std
    for cloudsat_var_name in cloudsat_var_name_list:
        cloudsat_var = np.concatenate(cloudsat_var_dic[cloudsat_var_name])
        cloudsat_modis_normalize_dic[cloudsat_var_name]['mean'] = cloudsat_var.mean()
        cloudsat_modis_normalize_dic[cloudsat_var_name]['std'] = cloudsat_var.std() + 1e-12
    for modis_var_name in modis_cont_var_name_list:
        modis_var = np.concatenate(modis_var_dic[modis_var_name])
        cloudsat_modis_normalize_dic[modis_var_name]['mean'] = modis_var.mean()
        cloudsat_modis_normalize_dic[modis_var_name]['std'] = modis_var.std() + 1e-12
    # Use the lowest 1st and highest 99th percentiles across standardized files.
    radiance_max = -np.inf * np.ones_like(radiance_mean)
    radiance_min = np.inf * np.ones_like(radiance_mean)
    q_low = 0.01
    q_high = 0.99
    for cloudsat_modis_path in tqdm(cloudsat_modis_path_list):
        with xr.open_dataset(cloudsat_modis_path) as ds:
            for cloudsat_var_name in cloudsat_var_name_list:
                cloudsat_var = np.asarray(ds[cloudsat_var_name].values, dtype = np.float32).flatten()
                cloudsat_var = cloudsat_var[np.where(cloudsat_var > 0)]
                if len(cloudsat_var) > 0:
                    cloudsat_var = np.arcsinh(cloudsat_var)
                    cloudsat_var = (cloudsat_var - cloudsat_modis_normalize_dic[cloudsat_var_name]['mean']) / cloudsat_modis_normalize_dic[cloudsat_var_name]['std']
                    cloudsat_modis_normalize_dic[cloudsat_var_name]['max'] = max(cloudsat_modis_normalize_dic[cloudsat_var_name]['max'], np.quantile(cloudsat_var, q_high))
                    cloudsat_modis_normalize_dic[cloudsat_var_name]['min'] = min(cloudsat_modis_normalize_dic[cloudsat_var_name]['min'], np.quantile(cloudsat_var, q_low))
            for modis_var_name in modis_cont_var_name_list:
                modis_var = select_modis_var(ds[modis_var_name].values, modis_var_name)
                if len(modis_var) > 0:
                    modis_var = np.arcsinh(modis_var)
                    modis_var = (modis_var - cloudsat_modis_normalize_dic[modis_var_name]['mean']) / cloudsat_modis_normalize_dic[modis_var_name]['std']
                    cloudsat_modis_normalize_dic[modis_var_name]['max'] = max(cloudsat_modis_normalize_dic[modis_var_name]['max'], np.quantile(modis_var, q_high))
                    cloudsat_modis_normalize_dic[modis_var_name]['min'] = min(cloudsat_modis_normalize_dic[modis_var_name]['min'], np.quantile(modis_var, q_low))
            radiance = np.asarray(ds[radiance_var_name].values, dtype = np.float32)
            radiance[np.where(radiance < 0)] = 0
            radiance = np.arcsinh(radiance)
            radiance = (radiance - cloudsat_modis_normalize_dic['radiance']['mean'].reshape(radiance.shape[0], 1, 1)) / cloudsat_modis_normalize_dic['radiance']['std'].reshape(radiance.shape[0], 1, 1)
            radiance_max = np.maximum(radiance_max, np.quantile(radiance, q_high, axis = (1, 2)))
            radiance_min = np.minimum(radiance_min, np.quantile(radiance, q_low, axis = (1, 2)))
    cloudsat_modis_normalize_dic['radiance']['max'] = radiance_max
    cloudsat_modis_normalize_dic['radiance']['min'] = radiance_min
    os.makedirs(normalize_loc, exist_ok = True)
    with open(normalize_loc + '/cloudsat_modis_normalize.pkl', 'wb') as file:
        pickle.dump(cloudsat_modis_normalize_dic, file)
    print(cloudsat_modis_normalize_dic)

# Input directories for the original CloudSat and Aqua MODIS products.
cloudsat_loc = '/CloudSat'

modis_loc = '/MODIS'

# Store matched segments under CloudSat_MODIS/<year>/<YYYY.MM.DD>/.
cloudsat_modis_root_loc = abspath + '/DataSet/CloudSat_MODIS'

cloudsat_modis_loc = cloudsat_modis_root_loc

# Save normalization parameters for the training period.
normalize_loc = abspath + '/Normalize'

if __name__ == '__main__':
    for year in [2006, 2007, 2008, 2009, 2010]:
        cloudsat_modis_loc = os.path.join(cloudsat_modis_root_loc, str(year))

        process_cloudsat_modis(num_workers = 20, year = year)

        check_cloudsat_modis_missing(num_workers = 20, year = year)

        
    # Restore the root path to sample training files across years.
    cloudsat_modis_loc = cloudsat_modis_root_loc

    get_cloudsat_modis_normalize()