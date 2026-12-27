"""
Interpolate ERA5 pressure-level data to the matched MODIS strips.

Run D1_CloudSat_MODIS.py first and set the input and output paths below.
This script combines pressure levels into annual ERA5 files and samples
each strip at its MODIS acquisition time and center-column locations.

Each output file contains temperature, relative humidity, and pressure on
the 80 model levels. The final step estimates normalization statistics from
a subset of the training-period files in DataSet/ERA5_MODIS.
"""
import os
import glob
import pickle
import random
import datetime
import multiprocessing
import numpy as np
import xarray as xr
from tqdm import tqdm
import M0_Utils

abspath = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

def concat_era5():
    os.makedirs(era5_concat_loc, exist_ok = True)
    year_list = list(range(2006, 2012))
    pressure_list = [20, 30, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
    for year in year_list:
        z_list = []
        r_list = []
        t_list = []
        for pressure in pressure_list:
            print(pressure)
            era5_path = era5_level_loc + f'/{year}/{year}_{pressure}hPa.nc'
            era5 = xr.open_dataset(era5_path)
            z = era5['z'].loc[:, :, 70:-70]
            r = era5['r'].loc[:, :, 70:-70]
            t = era5['t'].loc[:, :, 70:-70]
            z_list.append(z)
            r_list.append(r)
            t_list.append(t)
        z_list = xr.concat(z_list, dim = 'pressure_level')
        print(z_list)
        r_list = xr.concat(r_list, dim = 'pressure_level')
        print(r_list)
        t_list = xr.concat(t_list, dim = 'pressure_level')
        print(t_list)
        data = xr.Dataset({'z':z_list, 'r':r_list, 't':t_list})
        print(data)
        data.to_netcdf(era5_concat_loc + f'/{year}.nc')

def process_one_era5(cloudsat_modis_path):
    cloudsat_date = os.path.basename(cloudsat_modis_path).split('_')[1][:-6]
    cloudsat_year = cloudsat_date.split('.')[0]
    modis_date = os.path.basename(cloudsat_modis_path).split('_')[3]
    modis_year = modis_date.split('.')[0]
    date = os.path.basename(cloudsat_modis_path)[:-3]
    save_dir = era5_loc + f'/{cloudsat_year}/{cloudsat_date}'
    save_path = save_dir + f'/era5_{date}.nc'
    def need_next_year(modis_date):
        # After 18:00 UTC on December 31, interpolation needs the next year's first field.
        dt = datetime.datetime.strptime(modis_date, '%Y.%m.%d.%H.%M')
        return (dt.month == 12 and dt.day == 31 and (dt.hour > 18 or (dt.hour == 18 and dt.minute > 0)))
    if not os.path.exists(save_path):
        with xr.open_dataset(cloudsat_modis_path) as cloudsat_modis:
            # Sample ERA5 at the center pixel of each matched MODIS row.
            width_center = cloudsat_modis.sizes['width'] // 2
            n_point = cloudsat_modis.sizes['point']
            profile_lat = np.asarray(cloudsat_modis['modis_lat'][:, width_center].values, dtype = np.float64)
            profile_lon = np.asarray(cloudsat_modis['modis_lon'][:, width_center].values, dtype = np.float64)
            if (profile_lat.shape != (n_point,) or profile_lon.shape != (n_point,)):
                print(f'Warning: center-column geolocation shape mismatch, '
                      f'skip file: {cloudsat_modis_path}, n_point={n_point}, lat_shape={profile_lat.shape}, lon_shape={profile_lon.shape}')
                return
            valid_geo = (np.isfinite(profile_lat) & np.isfinite(profile_lon) & (profile_lat >= -90.0) & (profile_lat <= 90.0) & (profile_lon >= -180.0) & (profile_lon <= 360.0))
            if not np.all(valid_geo):
                bad_idx = np.where(~valid_geo)[0]
                n_bad = bad_idx.size
                n_nan_lat = np.count_nonzero(~np.isfinite(profile_lat))
                n_nan_lon = np.count_nonzero(~np.isfinite(profile_lon))
                n_bad_lat_range = np.count_nonzero(np.isfinite(profile_lat) & ((profile_lat < -90.0) | (profile_lat > 90.0)))
                n_bad_lon_range = np.count_nonzero(np.isfinite(profile_lon) & ((profile_lon < -180.0) | (profile_lon > 360.0)))
                print(f'Warning: invalid center-column geolocation, skip file: {cloudsat_modis_path}, '
                      f'n_point={n_point}, n_bad={n_bad}, n_nonfinite_lat={n_nan_lat}, n_nonfinite_lon={n_nan_lon}, n_bad_lat_range={n_bad_lat_range}, n_bad_lon_range={n_bad_lon_range}')
                return
            profile_lon = np.mod(profile_lon, 360.0)
            era5_this = xr.open_dataset(era5_concat_loc + f'/{modis_year}.nc')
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
                print(f'{date}, np.isnan(era5_idx) == True')
                raise ValueError(f'{date}, np.isnan(era5_idx) == True')
            os.makedirs(save_dir, exist_ok = True)
            t = era5_idx[0]
            r = era5_idx[1]
            p = era5_idx[2]
            if (t <= 0).any() or (p <= 0).any():
                print(f'bad ERA5 t/p: {date}, t range=({np.nanmin(t)}, {np.nanmax(t)}), p range=({np.nanmin(p)}, {np.nanmax(p)})')
                raise ValueError(f'bad ERA5 t/p: {date}, t range=({np.nanmin(t)}, {np.nanmax(t)}), p range=({np.nanmin(p)}, {np.nanmax(p)})')
            era5_idx = era5_idx.astype(np.float32)
            data = xr.Dataset({
                't':(('point', 'cloudsat_height'), era5_idx[0]), 'r':(('point', 'cloudsat_height'), era5_idx[1]), 'p':(('point', 'cloudsat_height'), era5_idx[2]), \
            }, coords = {'point':np.arange(era5_idx[0].shape[0]), 'cloudsat_height':np.arange(era5_idx[0].shape[1])})
            data.to_netcdf(save_path)
            print(date)

def process_era5(num_workers):
    cloudsat_modis_path_list_all = sorted(glob.glob(cloudsat_modis_loc + f'/*/*/cloudsat_*_modis_*_*.nc'))
    cloudsat_modis_path_list = []
    for cloudsat_modis_path in cloudsat_modis_path_list_all:
        cloudsat_date = os.path.basename(cloudsat_modis_path).split('_')[1][:-6]
        cloudsat_year = cloudsat_date.split('.')[0]
        date = os.path.basename(cloudsat_modis_path)[:-3]
        save_dir = era5_loc + f'/{cloudsat_year}/{cloudsat_date}'
        save_path = save_dir + f'/era5_{date}.nc'
        if not os.path.exists(save_path):
            cloudsat_modis_path_list.append(cloudsat_modis_path)
    print(len(cloudsat_modis_path_list))
    with multiprocessing.Pool(processes = num_workers) as pool:
        pool.map(process_one_era5, cloudsat_modis_path_list)

def get_era5_normalize():
    date_list = M0_Utils.get_date_list('2006.06.01', '2009.06.30')
    era5_path_list = []
    for date in date_list:
        era5_path_list.extend(sorted(glob.glob(era5_loc + f'/*/{date}/*cloudsat_*_modis_*_*.nc')))
    print(len(era5_path_list))
    seed = 42
    np.random.seed(seed)
    random.seed(seed)
    era5_path_list = random.sample(era5_path_list, len(era5_path_list) // 10)
    def empty_stat():
        return {'mean': None, 'std': None, 'max': -np.inf, 'min': np.inf}
    era5_normalize_dic = {'t': empty_stat(), 'r': empty_stat(), 'p': empty_stat(),}
    era5_var_name_list = ['t', 'r', 'p']
    era5_sum = None
    era5_sq_sum = None
    era5_count = 0
    # Compute statistics in physical units before standardizing each variable.
    for era5_path in tqdm(era5_path_list):
        with xr.open_dataset(era5_path) as ds:
            era5 = np.stack([np.asarray(ds[v].values, dtype = np.float32) for v in era5_var_name_list], axis = 0)
            if era5_sum is None:
                era5_sum = np.zeros(3, dtype = np.float64)
                era5_sq_sum = np.zeros(3, dtype = np.float64)
            era5_sum = era5_sum + era5.sum(axis = (1, 2))
            era5_sq_sum = era5_sq_sum + (era5 ** 2).sum(axis = (1, 2))
            era5_count = era5_count + era5.shape[1] * era5.shape[2]
    era5_mean = era5_sum / era5_count
    era5_std = np.sqrt(np.maximum((era5_sq_sum / era5_count) - (era5_mean ** 2), 1e-12))
    for i, era5_var_name in enumerate(era5_var_name_list):
        era5_normalize_dic[era5_var_name]['mean'] = era5_mean[i]
        era5_normalize_dic[era5_var_name]['std'] = era5_std[i]
    # Take the outer bounds of the per-file 1st and 99th percentiles.
    q_low = 0.01
    q_high = 0.99
    for era5_path in tqdm(era5_path_list):
        with xr.open_dataset(era5_path) as ds:
            era5 = np.stack([np.asarray(ds[v].values, dtype = np.float32) for v in era5_var_name_list], axis = 0)
            for i, era5_var_name in enumerate(era5_var_name_list):
                era5_idx = (era5[i] - era5_normalize_dic[era5_var_name]['mean']) / era5_normalize_dic[era5_var_name]['std']
                era5_normalize_dic[era5_var_name]['max'] = max(era5_normalize_dic[era5_var_name]['max'], np.quantile(era5_idx, q_high))
                era5_normalize_dic[era5_var_name]['min'] = min(era5_normalize_dic[era5_var_name]['min'], np.quantile(era5_idx, q_low))
    os.makedirs(normalize_loc, exist_ok = True)
    with open(normalize_loc + '/era5_normalize.pkl', 'wb') as file:
        pickle.dump(era5_normalize_dic, file)
    print(era5_normalize_dic)

# Original ERA5 files, one per year and pressure level.
era5_level_loc = '/ERA5/ERA5_level'

# Annual ERA5 files with all pressure levels.
era5_concat_loc = abspath + '/DataSet/ERA5'

# Matched segments from D1_CloudSat_MODIS.py.
cloudsat_modis_loc = abspath + '/DataSet/CloudSat_MODIS'

# ERA5 profiles for the matched segments.
era5_loc = abspath+ '/DataSet/ERA5_MODIS'

# Training-period normalization parameters.
normalize_loc = abspath + '/Normalize'

if __name__ == '__main__':
    concat_era5()

    process_era5(num_workers = 70)

    get_era5_normalize()