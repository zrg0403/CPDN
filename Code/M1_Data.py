"""
Load and normalize observations for CPDN training and inference.

Training and validation use matched CloudSat, MODIS, and ERA5 files.
Each window spans 256 along-track positions. The MODIS strip is 128 pixels
wide. The model uses 80 levels for the CloudSat and ERA5 profiles.

For the two examples, test_cases reads the matched profiles from the case
directory. The test_3d branch shifts the strip across the MODIS swath and
interpolates the gridded ERA5 fields to each new center line. Both branches
use the normalization parameters estimated from the training period.
"""
import os
import glob
import torch
import pickle
import random
import datetime
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from torch.utils.data import Dataset
import M0_Utils

def need_next_year(modis_date):
    # Only times after 18:00 UTC on December 31 need the next year's first ERA5 field.
    dt = datetime.datetime.strptime(modis_date, '%Y.%m.%d.%H.%M')
    return (dt.month == 12 and dt.day == 31 and (dt.hour > 18 or (dt.hour == 18 and dt.minute > 0)))

def convert_normalize_modis_radiance(var, var_mean, var_std, var_max, var_min):
    var = np.asarray(var, dtype = np.float32).copy()
    var_mean = var_mean.reshape(var.shape[0], 1, 1)
    var_std = var_std.reshape(var.shape[0], 1, 1)
    var_max = var_max.reshape(var.shape[0], 1, 1)
    var_min = var_min.reshape(var.shape[0], 1, 1)
    invalid = (~np.isfinite(var)) | (var <= 0)
    var[invalid] = 0
    var = np.arcsinh(var)
    var = (var - var_mean) / var_std
    var = np.clip(var, var_min, None)
    var = (var - var_min) / (var_max - var_min + 1e-12)
    var = ((var * 2) - 1) * 0.95
    # Reserve -1 for missing or nonpositive radiances.
    var[invalid] = -1
    return var

def convert_normalize_cloudsat_modis(var_name_list, var, var_mean, var_std, var_max, var_min):
    var = np.asarray(var, dtype = np.float32).copy()
    out = np.empty_like(var, dtype = np.float32)
    for i, var_name in enumerate(var_name_list):
        x = var[i].copy()
        if var_name == 'height':
            # Zero elevation is valid over the ocean and low-lying land.
            x = np.arcsinh(x)
            x = (x - var_mean[i]) / (var_std[i] + 1e-12)
            x = np.clip(x, var_min[i], None)
            x = (x - var_min[i]) / (var_max[i] - var_min[i] + 1e-12)
            x = ((x * 2) - 1) * 0.95
            out[i] = x
        elif var_name in ['cp', 'cmlf']:
            # Scale positive category codes by the largest code for this variable.
            invalid = (~np.isfinite(x)) | (x <= 0)
            x[~np.isfinite(x)] = 0
            max_value = var_max[i]
            if max_value is None or max_value <= 0:
                raise ValueError(f'Invalid max value for {var_name}: {max_value}')
            x = (x / (max_value + 1e-12)) * 2 - 1
            x[invalid] = -1
            out[i] = x
        else:
            # Treat missing and nonpositive cloud properties as invalid.
            invalid = (~np.isfinite(x)) | (x <= 0)
            x[invalid] = 0
            x = np.arcsinh(x)
            x = (x - var_mean[i]) / (var_std[i] + 1e-12)
            x = np.clip(x, var_min[i], None)
            x = (x - var_min[i]) / (var_max[i] - var_min[i] + 1e-12)
            x = ((x * 2) - 1) * 0.95
            x[invalid] = -1
            out[i] = x
    return out

def convert_normalize_era5(var, var_mean, var_std, var_max, var_min):
    var = np.asarray(var, dtype = np.float32).copy()
    var_mean = var_mean.reshape(var.shape[0], 1, 1)
    var_std = var_std.reshape(var.shape[0], 1, 1)
    var_max = var_max.reshape(var.shape[0], 1, 1)
    var_min = var_min.reshape(var.shape[0], 1, 1)
    var = (var - var_mean) / (var_std + 1e-12)
    var = np.clip(var, var_min, None)
    var = (var - var_min) / (var_max - var_min + 1e-12)
    var = ((var * 2) - 1) * 0.95
    return var

def _circular_lon_mean(lon):
    lon = np.asarray(lon, dtype = np.float64)
    lon = lon[np.isfinite(lon)]
    if lon.size == 0:
        return 0.0
    lon_rad = np.deg2rad(lon)
    mean_angle = np.arctan2(np.nanmean(np.sin(lon_rad)), np.nanmean(np.cos(lon_rad)))
    return np.mod(np.rad2deg(mean_angle), 360.0)

def _wrap_lon_to_ref(lon, ref):
    return ((np.asarray(lon, dtype = np.float64) - ref + 180.0) % 360.0) + ref - 180.0

def _match_points_to_modis_swath(target_lat, target_lon, modis_lat, modis_lon, max_dist_km = 1):
    """
    Find the nearest native MODIS pixel for each target position.

    Return swath row and column indices and the distance to each pixel center
    in kilometers. Distances above max_dist_km trigger a warning.
    """
    target_lat = np.asarray(target_lat, dtype = np.float64)
    target_lon = np.mod(np.asarray(target_lon, dtype = np.float64), 360.0)
    modis_lat = np.asarray(modis_lat, dtype = np.float64)
    modis_lon = np.mod(np.asarray(modis_lon, dtype = np.float64), 360.0)
    nrow, ncol = modis_lat.shape
    valid_target = (np.isfinite(target_lat) & np.isfinite(target_lon) & (target_lat >= -90.0) & (target_lat <= 90.0))
    if not np.all(valid_target):
        raise ValueError('target CloudSat/MODIS track contains invalid lat/lon.')
    lon_ref = _circular_lon_mean(np.concatenate([target_lon[np.isfinite(target_lon)], modis_lon[np.isfinite(modis_lon)]]))
    target_lon_proc = _wrap_lon_to_ref(target_lon, lon_ref)
    modis_lon_proc = _wrap_lon_to_ref(modis_lon, lon_ref)
    lat0 = np.nanmedian(target_lat)
    lon0 = _circular_lon_mean(target_lon)
    lon0_proc = _wrap_lon_to_ref(np.array([lon0]), lon_ref)[0]
    margin_km = 80.0
    lat_margin_deg = margin_km / 111.32
    cos_lat0 = np.cos(np.deg2rad(lat0))
    cos_lat0 = max(abs(cos_lat0), 1e-3)
    lon_margin_deg = margin_km / (111.32 * cos_lat0)
    lat_min = np.nanmin(target_lat) - lat_margin_deg
    lat_max = np.nanmax(target_lat) + lat_margin_deg
    lon_min = np.nanmin(target_lon_proc) - lon_margin_deg
    lon_max = np.nanmax(target_lon_proc) + lon_margin_deg
    modis_valid = (np.isfinite(modis_lat) & np.isfinite(modis_lon_proc) & (modis_lat >= lat_min) & (modis_lat <= lat_max) & (modis_lon_proc >= lon_min) & (modis_lon_proc <= lon_max))
    if not np.any(modis_valid):
        raise ValueError('No valid MODIS pixels near target track.')
    src_flat = np.flatnonzero(modis_valid.ravel())
    src_lat = modis_lat.ravel()[src_flat]
    src_lon_proc = modis_lon_proc.ravel()[src_flat]
    src_x = (src_lon_proc - lon0_proc) * 111.32 * cos_lat0
    src_y = (src_lat - lat0) * 111.32
    tgt_x = (target_lon_proc - lon0_proc) * 111.32 * cos_lat0
    tgt_y = (target_lat - lat0) * 111.32
    tree = cKDTree(np.column_stack([src_x, src_y]))
    dist_km, nn = tree.query(np.column_stack([tgt_x, tgt_y]), k = 1)
    nn_flat = src_flat[nn]
    row_idx, col_idx = np.unravel_index(nn_flat, (nrow, ncol))
    if np.nanmax(dist_km) > max_dist_km:
        print(f'Warning: max MODIS-track match distance = {np.nanmax(dist_km):.3f} km > {max_dist_km:.3f} km')
    return row_idx.astype(int), col_idx.astype(int), dist_km.astype(np.float32)

def _distance_km(lat1, lon1, lat2, lon2, lat0 = None):
    lat1 = np.asarray(lat1, dtype = np.float64)
    lon1 = np.mod(np.asarray(lon1, dtype = np.float64), 360.0)
    lat2 = np.asarray(lat2, dtype = np.float64)
    lon2 = np.mod(np.asarray(lon2, dtype = np.float64), 360.0)
    if lat0 is None:
        lat0 = np.nanmedian(np.concatenate([lat1.ravel(), lat2.ravel()]))
    dlat = (lat2 - lat1) * 111.32
    dlon = (((lon2 - lon1 + 180.0) % 360.0) - 180.0) * 111.32 * np.cos(np.deg2rad(lat0))
    return np.sqrt(dlat ** 2 + dlon ** 2)

def profile_outputs_exist(profile_loc, date_idx):
    return all(os.path.isfile(os.path.join(profile_loc, f'{prefix}_{date_idx}.nc')) for prefix in ('output', 'output_sample', 'y', 'output_ensemble'))

class Data(Dataset):
    def __init__(self, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, datatype, cases_dic = None, center_lat = None):
        super().__init__()
        self.cloudsat_modis_loc = cloudsat_modis_loc
        self.datatype = datatype
        self.modis_var_name_list = ['height', 'cer', 'cot', 'cwp', 'cth', 'ctp', 'cp', 'cmlf']
        self.modis_angle_name_list = ['modis_lat', 'modis_lon']
        self.cloudsat_var_name_list = ['lwc', 'iwc', 'ler', 'ier']
        self.era5_var_name_list = ['t', 'r', 'p']
        self.soz_threshold = 80
        self.max_resample_retry = 50
        if datatype == 'train':
            date_list = M0_Utils.get_date_list('2006.06.01', '2009.06.30')
            era5_path_list = []
            for date in date_list:
                era5_path_list.extend(sorted(glob.glob(era5_loc + f'/*/{date}/era5_cloudsat_*_modis_*_*.nc')))
            self.era5_path_list = era5_path_list
            self.timelen = len(self.era5_path_list)
        elif datatype == 'val':
            date_list = M0_Utils.get_date_list('2009.07.01', '2009.12.31')
            era5_path_list = []
            for date in date_list:
                era5_path_list.extend(sorted(glob.glob(era5_loc + f'/*/{date}/era5_cloudsat_*_modis_*_*.nc')))
            self.era5_path_list = era5_path_list[::50]
            self.timelen = len(self.era5_path_list)
        elif datatype == 'test_2d':
            self.ensemble_profile_loc = save_loc + '/Test_2d'
            date_list = M0_Utils.get_date_list('2010.01.01', '2010.12.31')
            era5_path_list = []
            for date in date_list:
                era5_path_list.extend(sorted(glob.glob(era5_loc + f'/*/{date}/era5_cloudsat_*_modis_*_*.nc')))
            self.era5_path_list = era5_path_list[::50]
            self.timelen = len(self.era5_path_list)
        elif datatype == 'test_cases':
            cases_name = cases_dic['name']
            self.ensemble_profile_loc = save_loc + f'/Profile_Ensemble/{cases_name}'
            cases_date = cases_dic['date']
            modis_date = cases_date.split('_')[3]
            modis_year = modis_date.split('.')[0]
            self.cloudsat_modis_idx = save_loc + f'/DataSet/{cases_name}/{cases_date}.nc'
            era5_path_list = save_loc + f'/DataSet/{cases_name}/era5_{cases_date}.nc'
            if os.path.exists(era5_path_list) == False:
                with xr.open_dataset(self.cloudsat_modis_idx) as cloudsat_modis:
                    # Interpolate ERA5 at the strip center if the case has no saved profile file.
                    width_center = cloudsat_modis.sizes['width'] // 2
                    profile_lat = np.asarray(cloudsat_modis['modis_lat'][:, width_center].values)
                    profile_lon = np.asarray(cloudsat_modis['modis_lon'][:, width_center].values)
                    era5_this = xr.open_dataset(era5_concat_loc + f'/{modis_year}.nc')
                    profile_lat = np.asarray(profile_lat, dtype = np.float64)
                    profile_lon = np.asarray(profile_lon, dtype = np.float64)
                    if (not np.all(np.isfinite(profile_lat)) or not np.all(np.isfinite(profile_lon))):
                        bad_geo = (~np.isfinite(profile_lat) | ~np.isfinite(profile_lon))
                        bad_idx = np.where(bad_geo)[0]
                        raise ValueError(f'{cases_date}: center profile contains invalid latitude/longitude, n_bad={bad_idx.size}, first_bad_indices={bad_idx[:10].tolist()}')
                    era5_next = None
                    if need_next_year(modis_date):
                        print(f'{modis_date}, need_next_year_era5')
                        next_year = str(int(modis_year) + 1)
                        era5_next_path = era5_concat_loc + f'/{next_year}.nc'
                        era5_next = xr.open_dataset(era5_next_path)
                        era5 = xr.concat([era5_this.isel(valid_time = [-1]), era5_next.isel(valid_time = [0])], dim = 'valid_time')
                    else:
                        era5 = era5_this
                    era5_idx = M0_Utils.era5_to_profile(modis_date, profile_lat, profile_lon, era5)
                    if len(np.where(np.isnan(era5_idx) == True)[0]) > 0:
                        print(f'{cases_date}, np.isnan(era5_idx) == True')
                        raise ValueError(f'{cases_date}, np.isnan(era5_idx) == True')
                    t = era5_idx[0]
                    p = era5_idx[2]
                    if (t <= 0).any() or (p <= 0).any():
                        print(f'bad ERA5 t/p: {cases_date}, t range=({np.nanmin(t)}, {np.nanmax(t)}), p range=({np.nanmin(p)}, {np.nanmax(p)})')
                        raise ValueError(f'bad ERA5 t/p: {cases_date}, t range=({np.nanmin(t)}, {np.nanmax(t)}), p range=({np.nanmin(p)}, {np.nanmax(p)})')
                    era5_idx = era5_idx.astype(np.float32)
                    data = xr.Dataset({
                        't':(('point', 'cloudsat_height'), era5_idx[0]), 'r':(('point', 'cloudsat_height'), era5_idx[1]), 'p':(('point', 'cloudsat_height'), era5_idx[2]), \
                    }, coords = {'point':np.arange(era5_idx[0].shape[0]), 'cloudsat_height':np.arange(era5_idx[0].shape[1])})
                    os.makedirs(save_loc + f'/DataSet/{cases_name}', exist_ok = True)
                    data.to_netcdf(era5_path_list)
                    print(f'save ERA5 profile, {cases_date}')
            self.era5_path_list = [era5_path_list]
            self.timelen = len(self.era5_path_list)
        elif datatype == 'test_3d':
            cases_name = cases_dic['name']
            cases_date = cases_dic['date']
            modis_date = cases_date.split('_')[3]
            self.modis_path = save_loc + f'/DataSet/{cases_name}/modis_{modis_date}.nc'
            if not os.path.exists(self.modis_path):
                M0_Utils.process_modis_cases(modis_loc, save_loc, modis_date, cases_name)
            modis_idx = xr.open_dataset(self.modis_path)
            soz = np.asarray(modis_idx['soz'].values, dtype = np.float32)
            day_ratio = np.mean(np.isfinite(soz) & (soz >= 0) & (soz < self.soz_threshold))
            print(f'test_3d {cases_name}, day_ratio soz < {self.soz_threshold} = {day_ratio:.3f}')
            self.modis_date_idx = os.path.basename(self.modis_path).split('_')[1][:-3]
            modis_year_idx = self.modis_date_idx.split('.')[0]
            era5_this = xr.open_dataset(era5_concat_loc + f'/{modis_year_idx}.nc')
            era5_next = None
            if need_next_year(modis_date):
                print(f'{modis_date}, need_next_year_era5')
                next_year = str(int(modis_year_idx) + 1)
                era5_next_path = era5_concat_loc + f'/{next_year}.nc'
                era5_next = xr.open_dataset(era5_next_path)
                self.era5 = xr.concat([era5_this.isel(valid_time = [-1]), era5_next.isel(valid_time = [0])], dim = 'valid_time')
            else:
                self.era5 = era5_this
            self.modis_radiance_list_idx = np.asarray(modis_idx['radiance'].values, dtype = np.float32)
            modis_var_list_idx = []
            for modis_var_name in self.modis_var_name_list:
                modis_var_list_idx.append(np.asarray(modis_idx[modis_var_name].values, dtype = np.float32))
            self.modis_var_list_idx = np.asarray(modis_var_list_idx, dtype = np.float32)
            self.modis_lat = np.asarray(modis_idx['modis_lat'].values, dtype = np.float32)
            self.modis_lon = np.asarray(modis_idx['modis_lon'].values, dtype = np.float32)
            self.modis_angle_list_idx = np.asarray([self.modis_lat, self.modis_lon], dtype = np.float32)
            nrow = self.modis_lat.shape[0]
            ncol = self.modis_lat.shape[1]
            if self.modis_radiance_list_idx.shape[1:] != (nrow, ncol):
                raise ValueError(f'MODIS radiance shape mismatch: radiance={self.modis_radiance_list_idx.shape}, latlon={self.modis_lat.shape}')
            # Use the matched MODIS center column as the reference track for all shifts.
            cloudsat_modis_2d_path = save_loc + f'/DataSet/{cases_name}/{cases_date}.nc'
            cloudsat_modis_2d = xr.open_dataset(cloudsat_modis_2d_path)
            center_width_idx = cloudsat_modis_2d.sizes['width'] // 2
            track_lat = np.asarray(cloudsat_modis_2d['modis_lat'][:, center_width_idx].values, dtype = np.float64)
            track_lon = np.asarray(cloudsat_modis_2d['modis_lon'][:, center_width_idx].values, dtype = np.float64)
            if not ((np.all(np.diff(track_lat) > 1e-8)) or (np.all(np.diff(track_lat) < -1e-8))):
                raise ValueError(f'track_lat is not monotonic. track_lat_min={np.nanmin(track_lat):.8f}, track_lat_max={np.nanmax(track_lat):.8f}')
            min_diff = np.nanmin(np.abs(track_lat - center_lat))
            nearest_idx = np.where((np.abs(track_lat - center_lat)) <= min_diff + 1e-8)[0]
            if len(nearest_idx) != 1:
                raise ValueError(f'center_lat matches multiple track points. min_diff={min_diff:.10f}, n_nearest={len(nearest_idx)}, nearest_idx={nearest_idx[:20].tolist()}')
            center_idx = int(np.nanargmin(np.abs(track_lat - center_lat)))
            start = int(np.clip(center_idx - 128, 0, len(track_lat) - 256))
            slice_part = np.arange(start, start + 256)
            target_lat = track_lat[slice_part]
            target_lon = track_lon[slice_part]
            if not np.all(np.isfinite(target_lat)) or not np.all(np.isfinite(target_lon)):
                raise ValueError('Selected test_3d MODIS center track contains NaN/inf.')
            row_idx_list, col_idx_list, dist_km = _match_points_to_modis_swath(target_lat = target_lat, target_lon = target_lon, modis_lat = self.modis_lat, modis_lon = self.modis_lon, max_dist_km = 1)
            self.lat_idx_list = row_idx_list.astype(int)
            self.lon_idx_list = col_idx_list.astype(int)
            unique_rows = np.unique(self.lat_idx_list).size
            print(f'test_3d {cases_name}, {modis_date}: match_dist median={np.nanmedian(dist_km):.3f} km, p95={np.nanpercentile(dist_km, 95):.3f} km, max={np.nanmax(dist_km):.3f} km, unique_rows={unique_rows}')
            if unique_rows < 256:
                print(f'Warning: only {unique_rows} unique MODIS rows in 256-point test_3d track.')
            # Estimate the shift range from the median cross-track pixel spacing.
            half_width_left = 64
            half_width_right = 63
            domain_size_km = 200.0
            domain_half_km = domain_size_km / 2.0
            domain_margin_km = 5.0
            valid_step = ((self.lon_idx_list >= 0) & (self.lon_idx_list + 1 < ncol))
            if not np.any(valid_step):
                raise ValueError('No valid col+1 pixels for estimating cross-track pixel size.')
            col0 = self.lon_idx_list[valid_step]
            row0 = self.lat_idx_list[valid_step]
            step_km = _distance_km(self.modis_lat[row0, col0], self.modis_lon[row0, col0], self.modis_lat[row0, col0 + 1], self.modis_lon[row0, col0 + 1], lat0 = center_lat)
            km_per_col_pixel = float(np.nanmedian(step_km))
            if (not np.isfinite(km_per_col_pixel)) or (km_per_col_pixel <= 0):
                raise ValueError(f'Invalid km_per_col_pixel: {km_per_col_pixel}')
            shift_half_width = int(np.ceil((domain_half_km + domain_margin_km) / km_per_col_pixel))
            shift_candidates = np.arange(-shift_half_width, shift_half_width + 1, dtype = int)
            # Keep only shifts for which the full 128-pixel strip fits inside the swath.
            valid_shifts = []
            for shift in shift_candidates:
                col_center_shifted = self.lon_idx_list + shift
                col_min_idx = np.min(col_center_shifted - half_width_left)
                col_max_idx = np.max(col_center_shifted + half_width_right)
                row_min_idx = np.min(self.lat_idx_list)
                row_max_idx = np.max(self.lat_idx_list)
                if ((row_min_idx >= 0) and (row_max_idx < nrow) and (col_min_idx >= 0) and (col_max_idx < ncol)):
                    valid_shifts.append(shift)
            self.test_num_list = np.asarray(valid_shifts, dtype = int)
            self.timelen = len(self.test_num_list)
            if self.timelen == 0:
                raise ValueError(f'{datatype}, no valid cross-track shifts. nrow={nrow}, ncol={ncol}, col range=[{self.lon_idx_list.min()}, {self.lon_idx_list.max()}]')
            print(f'{datatype}, center_lat={center_lat:.2f}, km_per_col_pixel={km_per_col_pixel:.3f}, shift range=[{shift_candidates[0]}, {shift_candidates[-1]}], shifts={self.timelen}, range=[{self.test_num_list[0]}, {self.test_num_list[-1]}]')
        cloudsat_modis_normalize_dic = pickle.load(open(normalize_loc + '/cloudsat_modis_normalize.pkl', 'rb'))
        era5_normalize_dic = pickle.load(open(normalize_loc + '/era5_normalize.pkl', 'rb'))
        self.modis_radiance_mean_list = cloudsat_modis_normalize_dic['radiance']['mean']
        self.modis_radiance_std_list = cloudsat_modis_normalize_dic['radiance']['std']
        self.modis_radiance_max_list = cloudsat_modis_normalize_dic['radiance']['max']
        self.modis_radiance_min_list = cloudsat_modis_normalize_dic['radiance']['min']
        self.modis_var_mean_list = []
        self.modis_var_std_list = []
        self.modis_var_max_list = []
        self.modis_var_min_list = []
        for modis_var_name in self.modis_var_name_list:
            stat = cloudsat_modis_normalize_dic[modis_var_name]
            if modis_var_name in ['cp', 'cmlf']:
                self.modis_var_mean_list.append(0.0)
                self.modis_var_std_list.append(1.0)
                self.modis_var_max_list.append(stat['max'])
                self.modis_var_min_list.append(0.0)
            else:
                self.modis_var_mean_list.append(stat['mean'])
                self.modis_var_std_list.append(stat['std'])
                self.modis_var_max_list.append(stat['max'])
                self.modis_var_min_list.append(stat['min'])
        self.modis_var_mean_list = np.array(self.modis_var_mean_list)
        self.modis_var_std_list = np.array(self.modis_var_std_list)
        self.modis_var_max_list = np.array(self.modis_var_max_list)
        self.modis_var_min_list = np.array(self.modis_var_min_list)
        self.cloudsat_var_mean_list = []
        self.cloudsat_var_std_list = []
        self.cloudsat_var_max_list = []
        self.cloudsat_var_min_list = []
        for cloudsat_var_name in self.cloudsat_var_name_list:
            self.cloudsat_var_mean_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['mean'])
            self.cloudsat_var_std_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['std'])
            self.cloudsat_var_max_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['max'])
            self.cloudsat_var_min_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['min'])
        self.cloudsat_var_mean_list = np.array(self.cloudsat_var_mean_list)
        self.cloudsat_var_std_list = np.array(self.cloudsat_var_std_list)
        self.cloudsat_var_max_list = np.array(self.cloudsat_var_max_list)
        self.cloudsat_var_min_list = np.array(self.cloudsat_var_min_list)
        self.era5_var_mean_list = []
        self.era5_var_std_list = []
        self.era5_var_max_list = []
        self.era5_var_min_list = []
        for era5_var_name in self.era5_var_name_list:
            self.era5_var_mean_list.append(era5_normalize_dic[era5_var_name]['mean'])
            self.era5_var_std_list.append(era5_normalize_dic[era5_var_name]['std'])
            self.era5_var_max_list.append(era5_normalize_dic[era5_var_name]['max'])
            self.era5_var_min_list.append(era5_normalize_dic[era5_var_name]['min'])
        self.era5_var_mean_list = np.array(self.era5_var_mean_list)
        self.era5_var_std_list = np.array(self.era5_var_std_list)
        self.era5_var_max_list = np.array(self.era5_var_max_list)
        self.era5_var_min_list = np.array(self.era5_var_min_list)
        print(f'{datatype}, length= {self.timelen}')
    def __len__(self):
        return self.timelen
    def _get_daytime_starts(self, cloudsat_modis_ds, window_size):
        """
        Return the start indices of windows with valid daytime observations.

        Every pixel must have finite coordinates and a solar zenith angle from
        zero up to, but excluding, the configured threshold.
        """
        soz = np.asarray(cloudsat_modis_ds['soz'].values, dtype = np.float32)
        modis_lat = np.asarray(cloudsat_modis_ds['modis_lat'].values, dtype = np.float32)
        modis_lon = np.asarray(cloudsat_modis_ds['modis_lon'].values, dtype = np.float32)
        N = soz.shape[0]
        all_starts = np.arange(0, N - window_size + 1, dtype = int)
        valid_pixel = (np.isfinite(soz) & np.isfinite(modis_lat) & np.isfinite(modis_lon) & (soz >= 0.0) & (soz < self.soz_threshold))
        if np.all(valid_pixel):
            return all_starts.astype(int)
        row_day = np.all(valid_pixel, axis = 1)
        row_day_int = row_day.astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(row_day_int)])
        day_count = cs[all_starts + window_size] - cs[all_starts]
        valid_starts = all_starts[day_count == window_size]
        return valid_starts.astype(int)
    def _choose_train_val_start(self, cloudsat_modis_ds, valid_starts, window_size):
        """
        Choose a valid along-track window for training or validation.

        For training, sample a window containing positive LWC or IWC when
        possible, otherwise sample any valid window. For validation, use the
        valid window closest to the segment center.
        """
        valid_starts = np.asarray(valid_starts, dtype = int)
        if valid_starts.size == 0:
            return None
        N = cloudsat_modis_ds.sizes['point']
        if self.datatype == 'val':
            target_start = int(np.clip((N // 2) - (window_size // 2), 0, N - window_size))
            return int(valid_starts[np.argmin(np.abs(valid_starts - target_start))])
        lwc_all = np.asarray(cloudsat_modis_ds['lwc'].values, dtype = np.float32)
        iwc_all = np.asarray(cloudsat_modis_ds['iwc'].values, dtype = np.float32)
        cloud_row = ((lwc_all > 0).any(axis = 1)) | ((iwc_all > 0).any(axis = 1))
        cloud_int = cloud_row.astype(np.int32)
        cs_cloud = np.concatenate([[0], np.cumsum(cloud_int)])
        cloud_count = cs_cloud[valid_starts + window_size] - cs_cloud[valid_starts]
        cloudy_starts = valid_starts[cloud_count > 0]
        if cloudy_starts.size > 0:
            return int(np.random.choice(cloudy_starts))
        return int(np.random.choice(valid_starts))
    def __getitem__(self, idx):
        if (self.datatype == 'train') or (self.datatype == 'val'):
            window_size = 256
            for retry_num in range(self.max_resample_retry):
                if retry_num == 0:
                    real_idx = idx
                else:
                    if self.datatype == 'val':
                        real_idx = (idx + retry_num) % self.timelen
                    else:
                        real_idx = random.randint(0, self.timelen - 1)
                    print(f'Warning: {self.datatype} sample idx={idx} has no valid SZA window. Resample another file: real_idx={real_idx}, retry={retry_num}')
                era5_path = self.era5_path_list[real_idx]
                date_idx = os.path.basename(era5_path)[5:-3]
                cloudsat_date_idx = os.path.basename(date_idx).split('_')[1][:-6]
                cloudsat_year_idx = cloudsat_date_idx.split('.')[0]
                cloudsat_modis_path = self.cloudsat_modis_loc + f'/{cloudsat_year_idx}/{cloudsat_date_idx}/{date_idx}.nc'
                with xr.open_dataset(era5_path) as era5_ds, xr.open_dataset(cloudsat_modis_path) as cloudsat_modis_idx:
                    cloudsat_modis_point_idx = np.asarray(cloudsat_modis_idx['point'].values)
                    N = len(cloudsat_modis_point_idx)
                    if N < window_size:
                        continue
                    valid_starts = self._get_daytime_starts(cloudsat_modis_idx, window_size = window_size)
                    if valid_starts.size == 0:
                        continue
                    idx_random_start_idx = self._choose_train_val_start(cloudsat_modis_idx, valid_starts, window_size = window_size)
                    if idx_random_start_idx is None:
                        continue
                    idx_random_lon_idx = np.arange(idx_random_start_idx, idx_random_start_idx + window_size).astype(int)
                    modis_radiance_list_idx = np.asarray(cloudsat_modis_idx['radiance'].values, dtype = np.float32)[:, idx_random_lon_idx, :]
                    modis_var_list_idx = []
                    for modis_var_name in self.modis_var_name_list:
                        modis_var_list_idx.append(np.asarray(cloudsat_modis_idx[modis_var_name].values, dtype = np.float32)[idx_random_lon_idx, :])
                    modis_var_list_idx = np.asarray(modis_var_list_idx, dtype = np.float32)
                    modis_angle_list_idx = []
                    for modis_angle_name in self.modis_angle_name_list:
                        modis_angle_list_idx.append(np.asarray(cloudsat_modis_idx[modis_angle_name].values, dtype = np.float32)[idx_random_lon_idx, :])
                    modis_angle_list_idx = np.asarray(modis_angle_list_idx, dtype = np.float32)
                    cloudsat_var_list_idx = []
                    for cloudsat_var_name in self.cloudsat_var_name_list:
                        cloudsat_var_list_idx.append(np.asarray(cloudsat_modis_idx[cloudsat_var_name].values, dtype = np.float32)[idx_random_lon_idx, :])
                    cloudsat_var_list_idx = np.asarray(cloudsat_var_list_idx, dtype = np.float32)
                    era5_idx = np.asarray([era5_ds[name].values for name in self.era5_var_name_list], dtype = np.float32)
                    if era5_idx.shape[1] != N:
                        raise ValueError(f'point mismatch: {date_idx}, ERA5 point={era5_idx.shape[1]}, CloudSat-MODIS point={N}')
                    era5_idx = era5_idx[:, idx_random_lon_idx, :]
                    modis_radiance_list_idx = convert_normalize_modis_radiance(modis_radiance_list_idx, self.modis_radiance_mean_list, self.modis_radiance_std_list, self.modis_radiance_max_list, self.modis_radiance_min_list)
                    modis_var_list_idx = convert_normalize_cloudsat_modis(self.modis_var_name_list, modis_var_list_idx, self.modis_var_mean_list, self.modis_var_std_list, self.modis_var_max_list, self.modis_var_min_list)
                    modis_angle_list_idx = np.concatenate([np.sin(np.deg2rad(modis_angle_list_idx)), np.cos(np.deg2rad(modis_angle_list_idx))])
                    era5_idx = convert_normalize_era5(era5_idx, self.era5_var_mean_list, self.era5_var_std_list, self.era5_var_max_list, self.era5_var_min_list)
                    cloudsat_var_list_idx = convert_normalize_cloudsat_modis(self.cloudsat_var_name_list, cloudsat_var_list_idx, self.cloudsat_var_mean_list, self.cloudsat_var_std_list, self.cloudsat_var_max_list, self.cloudsat_var_min_list)
                    modis_radiance_list_idx = torch.tensor(modis_radiance_list_idx, dtype = torch.float32)
                    modis_var_list_idx = torch.tensor(modis_var_list_idx, dtype = torch.float32)
                    modis_angle_list_idx = torch.tensor(modis_angle_list_idx, dtype = torch.float32)
                    x = torch.cat([modis_radiance_list_idx, modis_var_list_idx, modis_angle_list_idx], dim = 0)
                    y = torch.tensor(cloudsat_var_list_idx[:, :, 20:100], dtype = torch.float32)
                    era5_idx = torch.tensor(era5_idx, dtype = torch.float32)
                    return x, y, era5_idx
            raise RuntimeError(f'Failed to sample a valid daytime {self.datatype} window after {self.max_resample_retry} retries. Original idx={idx}')
        elif self.datatype in ('test_2d', 'test_cases'):
            date_idx = os.path.basename(self.era5_path_list[idx])[5:-3]
            if profile_outputs_exist(self.ensemble_profile_loc, date_idx):
                return [], [], [], [], [], [], date_idx
            else:
                era5_idx = xr.open_dataset(self.era5_path_list[idx])
                cloudsat_date_idx = os.path.basename(date_idx).split('_')[1][:-6]
                cloudsat_year_idx = cloudsat_date_idx.split('.')[0]
                if self.datatype == 'test_2d':
                    cloudsat_modis_idx = xr.open_dataset(self.cloudsat_modis_loc + f'/{cloudsat_year_idx}/{cloudsat_date_idx}/{date_idx}.nc')
                elif self.datatype == 'test_cases':
                    cloudsat_modis_idx = xr.open_dataset(self.cloudsat_modis_idx)
                cloudsat_modis_point_idx = np.array(cloudsat_modis_idx['point'])
                if len(cloudsat_modis_point_idx) >= 256:
                    N = len(cloudsat_modis_point_idx)
                    window_size = 256
                    stride = 4
                    # Include the last full window even when the stride misses the end of the track.
                    starts = list(range(0, N - window_size + 1, stride))
                    starts.append(N - window_size)
                    starts = sorted(set(starts))
                    x_windows = []
                    y_windows = []
                    era5_windows = []
                    radiance_all = np.array(cloudsat_modis_idx['radiance'])
                    modis_var_all = {name:np.array(cloudsat_modis_idx[name]) for name in self.modis_var_name_list}
                    modis_angle_all = {name:np.array(cloudsat_modis_idx[name]) for name in self.modis_angle_name_list}
                    cloudsat_var_all = {name: np.array(cloudsat_modis_idx[name]) for name in self.cloudsat_var_name_list}
                    era5_var_all = {name:np.array(era5_idx[name]) for name in self.era5_var_name_list}
                    for s in starts:
                        idxs = np.arange(s, s + window_size, dtype = int)
                        rad_win = radiance_all[:, idxs, :]
                        modis_var_list_idx = []
                        for name in self.modis_var_name_list:
                            arr = modis_var_all[name]
                            var_win = arr[idxs, :]
                            modis_var_list_idx.append(var_win)
                        modis_var_stack = np.array(modis_var_list_idx)
                        angle_list = []
                        for name in self.modis_angle_name_list:
                            arr = modis_angle_all[name]
                            angle_win = arr[idxs, :]
                            angle_list.append(angle_win)
                        angle_stack = np.stack(angle_list, axis = 0)
                        angle_sin = np.sin(np.deg2rad(angle_stack))
                        angle_cos = np.cos(np.deg2rad(angle_stack))
                        angle_cat = np.concatenate([angle_sin, angle_cos], axis = 0)
                        cloudsat_list_idx = []
                        for name in self.cloudsat_var_name_list:
                            arr = cloudsat_var_all[name]
                            var_win = arr[idxs, :]
                            cloudsat_list_idx.append(var_win)
                        cloudsat_stack = np.array(cloudsat_list_idx)
                        era5_list_idx = []
                        for name in self.era5_var_name_list:
                            arr = era5_var_all[name]
                            var_win = arr[idxs, :]
                            era5_list_idx.append(var_win)
                        era5_stack = np.array(era5_list_idx)
                        rad_norm = convert_normalize_modis_radiance(rad_win, self.modis_radiance_mean_list, self.modis_radiance_std_list, self.modis_radiance_max_list, self.modis_radiance_min_list)
                        modis_var_norm = convert_normalize_cloudsat_modis(self.modis_var_name_list, modis_var_stack, self.modis_var_mean_list, self.modis_var_std_list, self.modis_var_max_list, self.modis_var_min_list)
                        cloudsat_norm = convert_normalize_cloudsat_modis(self.cloudsat_var_name_list, cloudsat_stack, self.cloudsat_var_mean_list, self.cloudsat_var_std_list, self.cloudsat_var_max_list, self.cloudsat_var_min_list)
                        era5_norm = convert_normalize_era5(era5_stack, self.era5_var_mean_list, self.era5_var_std_list, self.era5_var_max_list, self.era5_var_min_list)
                        angle_cat = angle_cat.astype(np.float32)
                        rad_t = torch.tensor(rad_norm, dtype = torch.float32)
                        var_t = torch.tensor(modis_var_norm, dtype = torch.float32)
                        angle_t = torch.tensor(angle_cat, dtype = torch.float32)
                        # Combine 15 radiances, 8 MODIS fields, and 4 geographic encodings.
                        x_t = torch.cat([rad_t, var_t, angle_t], dim = 0)
                        y_sel = cloudsat_norm[:, :, 20:100]
                        era5_sel = era5_norm
                        y_t = torch.tensor(y_sel, dtype = torch.float32)
                        era5_t = torch.tensor(era5_sel, dtype = torch.float32)
                        if not torch.isfinite(x_t).all():
                            bad_count = int((~torch.isfinite(x_t)).sum().item())
                            raise ValueError(f'{self.datatype}, date={date_idx}, window_start={s}: x_t contains NaN/Inf, n_bad={bad_count}')
                        if not torch.isfinite(era5_t).all():
                            bad_count = int((~torch.isfinite(era5_t)).sum().item())
                            raise ValueError(f'{self.datatype}, date={date_idx}, window_start={s}: era5_t contains NaN/Inf, n_bad={bad_count}')
                        x_windows.append(x_t)
                        y_windows.append(y_t)
                        era5_windows.append(era5_t)
                    x_batch = torch.stack(x_windows, dim = 0)
                    y_batch = torch.stack(y_windows, dim = 0)
                    era5_batch = torch.stack(era5_windows, dim = 0)
                    cloudsat_lat = torch.tensor(np.array(cloudsat_modis_idx['cloudsat_lat']), dtype = torch.float32)
                    cloudsat_lon = torch.tensor(np.array(cloudsat_modis_idx['cloudsat_lon']), dtype = torch.float32)
                    starts = torch.tensor(starts, dtype = torch.long)
                    return x_batch, y_batch, era5_batch, cloudsat_lat, cloudsat_lon, starts, date_idx
                else:
                    return [], [], [], [], [], [], date_idx
        elif self.datatype == 'test_3d':
            lat_idx = self.lat_idx_list
            lon_idx = self.lon_idx_list + self.test_num_list[idx]
            modis_radiance_width = []
            modis_var_width = []
            modis_angle_width = []
            for width_num in range(-64, 64, 1):
                modis_radiance_width.append(self.modis_radiance_list_idx[:, lat_idx, lon_idx + width_num])
                modis_var_width.append(self.modis_var_list_idx[:, lat_idx, lon_idx + width_num])
                modis_angle_width.append(self.modis_angle_list_idx[:, lat_idx, lon_idx + width_num])
            modis_radiance_width = np.array(modis_radiance_width).transpose(1, 2, 0)
            modis_var_width = np.array(modis_var_width).transpose(1, 2, 0)
            modis_angle_width = np.array(modis_angle_width).transpose(1, 2, 0)
            N = len(lat_idx)
            # Each shifted strip already spans 256 positions.
            idxs = np.arange(N, dtype = int)
            radiance_all = modis_radiance_width
            modis_var_all = modis_var_width
            modis_angle_all = modis_angle_width
            profile_lat = np.asarray(modis_angle_width[0, :, 64], dtype = np.float64)
            profile_lon = np.asarray(modis_angle_width[1, :, 64], dtype = np.float64)
            if (not np.all(np.isfinite(profile_lat)) or not np.all(np.isfinite(profile_lon))):
                bad_geo = (~np.isfinite(profile_lat) | ~np.isfinite(profile_lon))
                bad_idx = np.where(bad_geo)[0]
                raise ValueError(f'test_3d shift={self.test_num_list[idx]} contains invalid center-profile geolocation, n_bad={bad_idx.size}')
            era5_var_all = M0_Utils.era5_to_profile(self.modis_date_idx, profile_lat, profile_lon, self.era5)
            rad_win = radiance_all[:, idxs, :]
            modis_var_list_idx = []
            for name_num in range(len(self.modis_var_name_list)):
                arr = modis_var_all[name_num]
                var_win = arr[idxs, :]
                modis_var_list_idx.append(var_win)
            modis_var_stack = np.array(modis_var_list_idx)
            angle_list = []
            for name_num in range(len(self.modis_angle_name_list)):
                arr = modis_angle_all[name_num]
                angle_win = arr[idxs, :]
                angle_list.append(angle_win)
            angle_stack = np.stack(angle_list, axis = 0)
            angle_sin = np.sin(np.deg2rad(angle_stack))
            angle_cos = np.cos(np.deg2rad(angle_stack))
            angle_cat = np.concatenate([angle_sin, angle_cos], axis = 0)
            era5_list_idx = []
            for name_num in range(len(self.era5_var_name_list)):
                arr = era5_var_all[name_num]
                var_win = arr[idxs, :]
                era5_list_idx.append(var_win)
            era5_stack = np.array(era5_list_idx)
            rad_norm = convert_normalize_modis_radiance(rad_win, self.modis_radiance_mean_list, self.modis_radiance_std_list, self.modis_radiance_max_list, self.modis_radiance_min_list)
            modis_var_norm = convert_normalize_cloudsat_modis(self.modis_var_name_list, modis_var_stack, self.modis_var_mean_list, self.modis_var_std_list, self.modis_var_max_list, self.modis_var_min_list)
            era5_norm = convert_normalize_era5(era5_stack, self.era5_var_mean_list, self.era5_var_std_list, self.era5_var_max_list, self.era5_var_min_list)
            angle_cat = angle_cat.astype(np.float32)
            rad_t = torch.tensor(rad_norm, dtype = torch.float32)
            var_t = torch.tensor(modis_var_norm, dtype = torch.float32)
            angle_t = torch.tensor(angle_cat, dtype = torch.float32)
            x_t = torch.cat([rad_t, var_t, angle_t], dim = 0)
            era5_sel = era5_norm
            era5_t = torch.tensor(era5_sel, dtype = torch.float32)
            if not torch.isfinite(x_t).all():
                bad_count = int((~torch.isfinite(x_t)).sum().item())
                raise ValueError(f'test_3d shift={self.test_num_list[idx]}: x_t contains NaN/Inf, n_bad={bad_count}')
            if not torch.isfinite(era5_t).all():
                bad_count = int((~torch.isfinite(era5_t)).sum().item())
                raise ValueError(f'test_3d shift={self.test_num_list[idx]}: era5_t contains NaN/Inf, n_bad={bad_count}')
            # All ensemble members for a shift share the same MODIS and ERA5 inputs.
            num_samples = 64
            x_batch = x_t.unsqueeze(0).repeat(num_samples, 1, 1, 1)
            era5_batch = era5_t.unsqueeze(0).repeat(num_samples, 1, 1, 1)
            starts = torch.zeros(num_samples, dtype = torch.long)
            return x_batch, [], era5_batch, modis_angle_width[0, :, 64], modis_angle_width[1, :, 64], starts, self.test_num_list[idx]