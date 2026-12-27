"""
Shared routines for MODIS and ERA5 data preparation.

The ERA5 routines interpolate temperature, relative humidity, and pressure
to the requested time, profile locations, and vertical levels. They handle
longitude wraparound near the edge of the global grid.

The MODIS routines read radiances, geometry, and cloud properties from HDF
files and save the full swath used for cross-track reconstruction. Import
these functions from the preprocessing and data loading modules.
"""
import os
import glob
import datetime
import numpy as np
import xarray as xr
from pyhdf.VS import *
from pyhdf.HDF import *
from pyhdf.SD import SD, SDC

def get_date_list(start, end):
    s = datetime.datetime.strptime(start, '%Y.%m.%d')
    e = datetime.datetime.strptime(end, '%Y.%m.%d')
    days = (e - s).days
    return [] if days < 0 else [(s + datetime.timedelta(days = i)).strftime('%Y.%m.%d') for i in range(days + 1)]

def _parse_modis_date(modis_date_str:str) -> datetime.datetime:
    """Parse a MODIS timestamp in YYYY.MM.DD.HH.MM format."""
    parts = [int(x) for x in modis_date_str.split('.')]
    return datetime.datetime(parts[0], parts[1], parts[2], parts[3], parts[4])

def _interp_1d(x_col, v_col, zt):
    """
    Interpolate a vertical column linearly over its valid levels.

    Use the two lowest valid levels to extrapolate below the column. Leave
    targets above the column as NaN. If only one level is valid, assign its
    value to the nearest target level.
    """
    x_col = np.asarray(x_col, dtype = np.float64)
    v_col = np.asarray(v_col, dtype = np.float64)
    zt = np.asarray(zt, dtype = np.float64)
    mask = np.isfinite(x_col) & np.isfinite(v_col)
    n_valid = int(np.count_nonzero(mask))
    if n_valid >= 2:
        x_valid = x_col[mask]
        v_valid = v_col[mask]
        order = np.argsort(x_valid)
        x_sorted = x_valid[order]
        v_sorted = v_valid[order]
        y = np.interp(zt, x_sorted, v_sorted, left = np.nan, right = np.nan)
        x0, x1 = x_sorted[0], x_sorted[1]
        v0, v1 = v_sorted[0], v_sorted[1]
        if x1 != x0:
            slope_left = (v1 - v0) / (x1 - x0)
            left_mask = zt < x0
            y[left_mask] = v0 + slope_left * (zt[left_mask] - x0)
        else:
            # Use the lowest value if the two lowest levels coincide.
            left_mask = zt < x0
            y[left_mask] = v0
        return y.astype(np.float64)
    elif n_valid == 1:
        x_val = x_col[mask][0]
        v_val = v_col[mask][0]
        out = np.full_like(zt, np.nan, dtype = np.float64)
        idx = int(np.argmin(np.abs(zt - x_val)))
        out[idx] = float(v_val)
        return out
    else:
        return np.full_like(zt, np.nan, dtype = np.float64)

def _interp_lon_auto(da2d, lat_da, lon_da, edge_eps = 1.0):
    """Extend the longitude grid periodically only for targets near the seam."""
    lon_tgt = np.asarray(lon_da.values if hasattr(lon_da, "values") else lon_da, dtype = np.float64)
    lon_src = np.asarray(da2d.longitude.values, dtype = np.float64)
    need_wrap = (np.nanmin(lon_tgt) <= lon_src.min() + edge_eps) or (np.nanmax(lon_tgt) >= lon_src.max() - edge_eps)
    if not need_wrap:
        return da2d.interp(latitude = lat_da, longitude = lon_da, method = 'linear')
    da2d = da2d.assign_coords(longitude = np.mod(da2d.longitude, 360.0)).sortby('longitude')
    lon_src = da2d.longitude.values
    _, idx = np.unique(lon_src, return_index = True)
    da2d = da2d.isel(longitude = np.sort(idx))
    lon_src = da2d.longitude.values
    left = da2d.isel(longitude = -1).assign_coords(longitude = float(lon_src[-1]) - 360.0)
    right = da2d.isel(longitude = 0).assign_coords(longitude = float(lon_src[0]) + 360.0)
    da2d = xr.concat([left, da2d, right], dim = 'longitude').sortby('longitude')
    return da2d.interp(latitude = lat_da, longitude = lon_da, method = 'linear')

def era5_to_profile(modis_date_str:str, cloudsat_lat:np.ndarray, cloudsat_lon:np.ndarray, era_ds:xr.Dataset, z_min_km:float = 0, z_max_km:float = 19.2, dz_km:float = 0.24):
    """
    Interpolate ERA5 to the specified profile locations and MODIS time.

    Read temperature, relative humidity, and geopotential from t, r, and z on
    the valid_time, pressure_level, latitude, and longitude coordinates.
    Convert geopotential to geopotential height before vertical interpolation.

    Return an array of shape (3, P, H) for P positions and H levels. Channels
    contain temperature in K, relative humidity in percent, and pressure in
    hPa. The default grid has 80 levels from 0 to 18.96 km at 0.24 km
    intervals. The upper bound z_max_km is excluded.
    """
    target_dt = _parse_modis_date(modis_date_str)
    cloudsat_lat = np.asarray(cloudsat_lat, dtype = np.float64)
    cloudsat_lon = np.asarray(cloudsat_lon, dtype = np.float64)
    P = cloudsat_lat.size
    cloudsat_lon = np.mod(cloudsat_lon, 360.0)
    z_target_km = np.arange(z_min_km, z_max_km, dz_km)
    z_target_m = (z_target_km * 1000.0).astype(np.float64)
    H = z_target_m.size
    ds = era_ds
    if 'valid_time' in ds.coords:
        ds = ds.assign_coords(valid_time = ds['valid_time'].values.astype('datetime64[ns]'))
        ds = ds.sortby('valid_time')
    if ('latitude' in ds.coords) and (ds.latitude[0] > ds.latitude[-1]):
        ds = ds.sortby('latitude')
    if 'longitude' in ds.coords:
        ds = ds.assign_coords(longitude = np.mod(ds.longitude, 360.0))
        ds = ds.sortby('longitude')
        # Remove duplicate meridians after wrapping longitudes into [0, 360).
        lon_vals = ds.longitude.values
        _, unique_idx = np.unique(lon_vals, return_index = True)
        ds = ds.isel(longitude = np.sort(unique_idx))
    target_time = np.datetime64(target_dt, 'ns')
    era_times = np.array(ds['valid_time'].values).astype('datetime64[ns]')
    era_seconds = era_times.astype('datetime64[s]').astype(np.int64)
    target_sec = target_time.astype('datetime64[s]').astype(np.int64)
    if target_sec < era_seconds[0] or target_sec > era_seconds[-1]:
        raise ValueError(f"target time {target_dt} is outside ERA5 time range: "f"{era_times[0]} to {era_times[-1]}")
    plevel = ds['pressure_level'].values.astype(np.float64)
    if np.nanmax(plevel) < 100:
        raise ValueError(f"pressure_level does not look like real hPa values: {plevel}. ""Check ERA5 concat step.")
    j = int(np.searchsorted(era_seconds, target_sec, side = 'left'))
    if j == 0:
        idx0 = idx1 = 0
        w0, w1 = 1.0, 0.0
    elif j >= len(era_seconds):
        idx0 = idx1 = len(era_seconds) - 1
        w0, w1 = 1.0, 0.0
    elif era_seconds[j] == target_sec:
        idx0 = idx1 = j
        w0, w1 = 1.0, 0.0
    else:
        idx0 = j - 1
        idx1 = j
        dt = era_seconds[idx1] - era_seconds[idx0]
        w1 = (target_sec - era_seconds[idx0]) / dt
        w0 = 1.0 - w1
    point_da_lat = xr.DataArray(cloudsat_lat, dims = ('point',), coords = {'point':np.arange(P)})
    point_da_lon = xr.DataArray(cloudsat_lon, dims = ('point',), coords = {'point':np.arange(P)})
    plevel_da = xr.DataArray(plevel, dims = ['pressure_level'], coords = {'pressure_level':ds['pressure_level'].values})
    def _interp_one_era5_time(idx):
        """
        Interpolate one ERA5 time field horizontally, then vertically.

        Return temperature, relative humidity, and pressure in (3, P, H) order.
        """
        ds_t = ds['t'].isel(valid_time = idx)
        ds_r = ds['r'].isel(valid_time = idx)
        ds_z = ds['z'].isel(valid_time = idx)
        t_on_points = _interp_lon_auto(ds_t, point_da_lat, point_da_lon)
        r_on_points = _interp_lon_auto(ds_r, point_da_lat, point_da_lon)
        z_on_points = _interp_lon_auto(ds_z, point_da_lat, point_da_lon)
        # Convert geopotential in m^2 s^-2 to geopotential height in meters.
        z_geom_on_points = z_on_points / 9.80665
        t_vert = xr.apply_ufunc(
            _interp_1d,
            z_geom_on_points,
            t_on_points,
            input_core_dims = [['pressure_level'], ['pressure_level']],
            output_core_dims = [['height']],
            vectorize = True,
            kwargs = {'zt':z_target_m},
            dask = 'parallelized',
            output_dtypes = [np.float64],
        )
        r_vert = xr.apply_ufunc(
            _interp_1d,
            z_geom_on_points,
            r_on_points,
            input_core_dims = [['pressure_level'], ['pressure_level']],
            output_core_dims = [['height']],
            vectorize = True,
            kwargs = {'zt':z_target_m},
            dask = 'parallelized',
            output_dtypes = [np.float64],
        )
        p_vert = xr.apply_ufunc(
            _interp_1d,
            z_geom_on_points,
            plevel_da,
            input_core_dims = [['pressure_level'], ['pressure_level']],
            output_core_dims = [['height']],
            vectorize = True,
            kwargs = {'zt':z_target_m},
            dask = 'parallelized',
            output_dtypes = [np.float64],
        )
        t_np = t_vert.values
        r_np = r_vert.values
        p_np = p_vert.values
        if t_np.shape == (H, P):
            t_np = t_np.T
        if r_np.shape == (H, P):
            r_np = r_np.T
        if p_np.shape == (H, P):
            p_np = p_np.T
        if t_np.shape != (P, H):
            raise RuntimeError(f"Unexpected t_np shape {t_np.shape}, expected ({P}, {H})")
        if r_np.shape != (P, H):
            raise RuntimeError(f"Unexpected r_np shape {r_np.shape}, expected ({P}, {H})")
        if p_np.shape != (P, H):
            raise RuntimeError(f"Unexpected p_np shape {p_np.shape}, expected ({P}, {H})")
        return np.stack([t_np, r_np, p_np], axis = 0)
    # Interpolate in time using only finite values at each target level.
    profile0 = _interp_one_era5_time(idx0)
    if idx1 == idx0:
        profiles = profile0
    else:
        profile1 = _interp_one_era5_time(idx1)
        stack = np.stack([profile0, profile1], axis = 0)
        weights = np.array([w0, w1], dtype = np.float64)[:, None, None, None]
        valid_mask = np.isfinite(stack)
        numerator = np.sum(np.where(valid_mask, stack * weights, 0.0), axis = 0)
        denominator = np.sum(valid_mask.astype(np.float64) * weights, axis = 0)
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            profiles = numerator / denominator
        profiles[denominator == 0] = np.nan
    profiles[1] = np.clip(profiles[1], 0, 100)
    return profiles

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

def process_modis_cases(modis_loc, save_loc, modis_date, cases_name):
    output_loc = save_loc + f'/DataSet/{cases_name}'
    os.makedirs(output_loc, exist_ok = True)
    output_path = output_loc + f'/modis_{modis_date}.nc'
    modis_year = modis_date.split('.')[0]
    modis_month = modis_date.split('.')[1]
    modis_day = modis_date.split('.')[2]
    modis_hour = modis_date.split('.')[3]
    modis_minute = modis_date.split('.')[4]
    date_num = (datetime.date(int(modis_year), int(modis_month), int(modis_day)) - datetime.date(int(modis_year) - 1, 12, 31)).days
    modis_02_path = sorted(glob.glob(output_loc + f'/MYD021KM.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
    modis_03_path = sorted(glob.glob(output_loc + f'/MYD03.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
    modis_06_path = sorted(glob.glob(output_loc + f'/MYD06_L2.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
    if not ((len(modis_02_path) == 1) and (len(modis_03_path) == 1) and (len(modis_06_path) == 1)):
        modis_02_path = sorted(glob.glob(modis_loc + f'/MYD02/Day/{modis_year}/{modis_year}{modis_month}/MYD021KM.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
        modis_03_path = sorted(glob.glob(modis_loc + f'/MYD03/Day/{modis_year}/{modis_year}{modis_month}/MYD03.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
        modis_06_path = sorted(glob.glob(modis_loc + f'/MYD06/Day/{modis_year}/{modis_year}{modis_month}/MYD06_L2.A{modis_year}{str(date_num).zfill(3)}.{modis_hour}{modis_minute}.*.hdf'))
        if not ((len(modis_02_path) == 1) and (len(modis_03_path) == 1) and (len(modis_06_path) == 1)):
            print(f'{cases_name}: missing MODIS file, MYD02={len(modis_02_path)}, MYD03={len(modis_03_path)}, MYD06={len(modis_06_path)}')
            return
    (modis_lat, modis_lon, radiance, height, saa, saz, soa, soz, cer, cot, cwp, cth, ctp, cp, cmlf) = read_modis(modis_02_path[0], modis_03_path[0], modis_06_path[0])
    nrow, ncol = modis_lat.shape
    data = xr.Dataset({'radiance': (('channel', 'row', 'col'), radiance.astype(np.float32)), 'height': (('row', 'col'), height.astype(np.float32)), \
                       'saa': (('row', 'col'), saa.astype(np.float32)), 'saz': (('row', 'col'), saz.astype(np.float32)), 'soa': (('row', 'col'), soa.astype(np.float32)), 'soz': (('row', 'col'), soz.astype(np.float32)), \
                       'cer': (('row', 'col'), cer.astype(np.float32)), 'cot': (('row', 'col'), cot.astype(np.float32)), 'cwp': (('row', 'col'), cwp.astype(np.float32)), 'cth': (('row', 'col'), cth.astype(np.float32)), \
                       'ctp': (('row', 'col'), ctp.astype(np.float32)), 'cp': (('row', 'col'), cp.astype(np.float32)), 'cmlf': (('row', 'col'), cmlf.astype(np.float32)), \
                       'modis_lat': (('row', 'col'), modis_lat.astype(np.float32)), 'modis_lon': (('row', 'col'), modis_lon.astype(np.float32)), \
                        }, coords = {'row': np.arange(nrow), 'col': np.arange(ncol), 'channel': np.arange(radiance.shape[0])})
    data.to_netcdf(output_path)
    print(f'modis_{modis_date}: saved native swath, radiance={radiance.shape}, latlon={modis_lat.shape}')