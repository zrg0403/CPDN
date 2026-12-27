"""
Run SHDOM radiative transfer simulations for the two CPDN cloud fields.

This module prepares particle properties from the gridded cloud variables
and along-track ERA5 temperatures. It uses an ocean surface for Case1
and MCD43A1 Ross-Li parameters for the land surface in Case2.

The generated scripts build scattering tables and optical properties,
then run 1D and 3D calculations. SHDOM writes surface fluxes and directional
radiances. The workflow also saves downward surface fluxes in DSR.

Set the SHDOM executable path in Run.py and make sure the input data,
ice scattering database, tcsh, and MPI are available before running.
"""
import os
import re
import glob
import datetime
import numpy as np
import xarray as xr
import multiprocessing
from pyhdf.SD import SD, SDC
from scipy import ndimage, interpolate

def _save_part(filename, lwc, iwc, ler, ier, dx, dy, z_profile, t_profile):
    nx, ny, nz = lwc.shape
    with open(filename, 'w') as file:
        file.write('3\n') # SHDOM type 3 particle file
        file.write(f'{nx} {ny} {nz}\n')
        file.write(f'{dx:.4f} {dy:.4f}\n')
        file.write(' '.join(f'{z:.3f}' for z in z_profile) + '\n')
        file.write(' '.join(f'{t:.2f}' for t in t_profile) + '\n')
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    lwc_val = lwc[ix, iy, iz]
                    iwc_val = iwc[ix, iy, iz]
                    ler_val = ler[ix, iy, iz]
                    ier_val = ier[ix, iy, iz]
                    if lwc_val <= 0 and iwc_val <= 0:
                        continue
                    comps = []
                    if lwc_val > 0:
                        comps.extend([1, lwc_val, ler_val])  # Type 1 denotes liquid water.
                    if iwc_val > 0:
                        comps.extend([2, iwc_val, ier_val])  # Type 2 denotes ice.
                    numcomp = len(comps) // 3
                    line = f'{ix + 1:4d} {iy + 1:3d} {iz + 1:3d} {numcomp:1d} '
                    for j in range(numcomp):
                        line += f'{comps[3 * j + 0]:2d} {comps[3 * j + 1]:10.4e} {comps[3 * j + 2]:6.2f} '
                    file.write(line.strip() + '\n')

def _check_cloud_no_invalid(name, arr, cases_date):
    """Reject cloud fields containing NaN or infinite values."""
    invalid = ~np.isfinite(arr)
    if np.any(invalid):
        n_invalid = int(np.sum(invalid))
        first_idx = np.argwhere(invalid)[0]
        first_idx_str = tuple(int(i) for i in first_idx)
        raise ValueError(f'{cases_date}: {name} contains NaN or infinite values. invalid_count={n_invalid}, first_invalid_index={first_idx_str}, first_invalid_value={arr[first_idx_str]}')

def get_part(cases_dic, cloud_loc, era5_loc, part_loc):
    cases_date = cases_dic['date']
    cloudsat_date = cases_date.split('_')[1]
    modis_date = cases_date.split('_')[3]
    cloudsat_year = cloudsat_date.split('.')[0]
    cloudsat_month = cloudsat_date.split('.')[1]
    cloudsat_day = cloudsat_date.split('.')[2]
    modis_year = modis_date.split('.')[0]
    cloud = xr.open_dataset(cloud_loc + f'/domain.nc')
    lwc = (np.array(cloud['lwc']) / 1000)[::-1]
    iwc = (np.array(cloud['iwc']) / 1000)[::-1]
    ler = (np.array(cloud['ler']))[::-1]
    ier = (np.array(cloud['ier']))[::-1]
    _check_cloud_no_invalid('lwc', lwc, cases_date)
    _check_cloud_no_invalid('iwc', iwc, cases_date)
    _check_cloud_no_invalid('ler', ler, cases_date)
    _check_cloud_no_invalid('ier', ier, cases_date)
    # Apply the 1 mg m^-3 threshold to each phase after conversion to g m^-3.
    water_content_threshold = 1.0e-3
    valid_liquid = (np.isfinite(lwc) & (lwc > water_content_threshold))
    valid_ice = (np.isfinite(iwc) & (iwc > water_content_threshold))
    lwc = np.where(valid_liquid, lwc, 0.0)
    iwc = np.where(valid_ice, iwc, 0.0)
    # Use the same phase mask for water content and effective radius.
    ler = np.where(valid_liquid, np.clip(ler, 1.0, 30.0), 0.0)
    ier = np.where(valid_ice, np.clip(ier, 5.0, 120.0), 0.0)
    era5_path = os.path.join(era5_loc, cases_dic['name'], f'era5_{cases_date}.nc')
    t = np.array(xr.open_dataset(era5_path)['t'])
    t = np.mean(t, axis = 0)
    z = np.arange(0, 19.2, 0.24)
    print(f'cloud_shape:{lwc.shape}, t_shape:{t.shape}, z_shape:{z.shape}, lwc_max:{np.max(lwc)}, iwc_max:{np.max(iwc)}, ler_max:{np.max(ler)}, ier_max:{np.max(ier)}')
    _save_part(part_loc + '/part.txt', lwc, iwc, ler, ier, dx = 1, dy = 1, z_profile = z, t_profile = t)
    lwc = xr.Dataset({'lwc':(('x', 'y', 'z'), lwc)}, coords = {'x':np.arange(lwc.shape[0]), 'y':np.arange(lwc.shape[1]), 'z':np.arange(lwc.shape[2])})
    lwc.to_netcdf(part_loc + '/lwc.nc')
    iwc = xr.Dataset({'iwc':(('x', 'y', 'z'), iwc)}, coords = {'x':np.arange(iwc.shape[0]), 'y':np.arange(iwc.shape[1]), 'z':np.arange(iwc.shape[2])})
    iwc.to_netcdf(part_loc + '/iwc.nc')
    ler = xr.Dataset({'ler':(('x', 'y', 'z'), ler)}, coords = {'x':np.arange(ler.shape[0]), 'y':np.arange(ler.shape[1]), 'z':np.arange(ler.shape[2])})
    ler.to_netcdf(part_loc + '/ler.nc')
    ier = xr.Dataset({'ier':(('x', 'y', 'z'), ier)}, coords = {'x':np.arange(ier.shape[0]), 'y':np.arange(ier.shape[1]), 'z':np.arange(ier.shape[2])})
    ier.to_netcdf(part_loc + '/ier.nc')

def map_band(wav_list):
    """Match each wavelength in micrometers to the closest MODIS band (1–7)."""
    modis_band_centers = {1:0.645, 2:0.8585, 3:0.469, 4:0.555, 5:1.240, 6:1.640, 7:2.130}
    chosen = []
    for w in wav_list:
        best_band = min(modis_band_centers.keys(), key = lambda b:abs(modis_band_centers[b] - w))
        chosen.append(best_band)
    return chosen

def read_rossli(mcd43_path, band_index):
    """
    Read the packed MCD43A1 BRDF parameters for one MODIS band.

    Return the array, dataset attributes, and dataset name.
    """
    sd = SD(mcd43_path, SDC.READ)
    try:
        sds_dict = sd.datasets()
        key_str = f"BRDF_Albedo_Parameters_Band{band_index}"
        candidates = [name for name in sds_dict.keys() if key_str in name]
        if len(candidates) == 0:
            available = "\n".join(sds_dict.keys())
            raise KeyError(f"SDS not found: {key_str}\nAvailable datasets in the HDF file:\n{available}")
        sds_name = candidates[0]
        s = sd.select(sds_name)
        arr = s.get()
        attrs = s.attributes()
    finally:
        sd.end()
    return arr, attrs, sds_name

def read_qa(mcd43_path, band_index):
    """
    Read the mandatory quality flags for one MCD43A1 band.

    A value of 0 denotes a full BRDF inversion and 1 a magnitude inversion.
    """
    sd = SD(mcd43_path, SDC.READ)
    try:
        sds_dict = sd.datasets()
        key_str = f"BRDF_Albedo_Band_Mandatory_Quality_Band{band_index}"
        candidates = [name for name in sds_dict.keys() if key_str in name]
        if len(candidates) == 0:
            available = "\n".join(sds_dict.keys())
            raise KeyError(f"QA SDS not found: {key_str}\nAvailable datasets in the HDF file:\n{available}")
        sds_name = candidates[0]
        s = sd.select(sds_name)
        qa = s.get()
        attrs = s.attributes()
    finally:
        sd.end()
    return qa, attrs, sds_name

def read_mask(arr, attrs = None):
    """
    Decode the isotropic, volumetric, and geometric BRDF coefficients.

    Scale packed values from 0 through 32766
    by 0.001 and map other values to NaN.
    """
    raw = arr.astype(np.float32)
    fill_value = 32767.0
    scale = 0.001
    mask = ((raw == fill_value) | (raw < 0) | (raw > 32766))
    out = raw * scale
    out[mask] = np.nan
    return out.astype(np.float32)

def ensure_shape(arr):
    """Move the three BRDF coefficients to the last axis, yielding (ny, nx, 3)."""
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D BRDF parameter array, got shape {arr.shape}.")
    if arr.shape[-1] == 3:
        return arr
    if arr.shape[0] == 3:
        return np.moveaxis(arr, 0, -1)
    raise ValueError(f"Cannot determine the BRDF parameter axis for shape {arr.shape}. Expected (ny, nx, 3) or (3, ny, nx).")

def read_hv(path):
    """Extract horizontal and vertical tile indices from an MCD43A1 filename."""
    fname = os.path.basename(path)
    m = re.search(r"\.h(\d{2})v(\d{2})\.", fname)
    if m is None:
        raise ValueError(f"Cannot extract the MODIS tile indices from {fname}.\nThe filename must contain a tile tag such as .h10v05.")
    return int(m.group(1)), int(m.group(2))

def read_date(path):
    """Return the AYYYYDDD date tag, year, and day of year from the filename."""
    fname = os.path.basename(path)
    m = re.search(r"\.A(\d{4})(\d{3})\.", fname)
    if m is None:
        m = re.search(r"A(\d{4})(\d{3})", fname)
    if m is None:
        raise ValueError(f"Cannot extract the AYYYYDDD date tag from {fname}.")
    year = int(m.group(1))
    doy = int(m.group(2))
    date_tag = f"A{year}{doy:03d}"
    return date_tag, year, doy

def latlon_to_modis_sinusoidal(lat, lon):
    """Project latitude and longitude onto the MODIS sinusoidal grid in meters."""
    radius = 6371007.181
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    x = radius * lon_rad * np.cos(lat_rad)
    y = radius * lat_rad
    return x, y

def modis_tile_bounds(h, v):
    """Return the bounds of a MODIS sinusoidal tile in meters."""
    tile_size = 1111950.5196666666
    x_min_global = -20015109.354
    y_max_global = 10007554.677
    x_min = x_min_global + h * tile_size
    x_max = x_min + tile_size
    y_max = y_max_global - v * tile_size
    y_min = y_max - tile_size
    return x_min, x_max, y_min, y_max

def normalize_rossli_file_list(rossli_loc):
    """Collect HDF files from a directory, a single path, or a list of paths."""
    if isinstance(rossli_loc, (list, tuple)):
        files = sorted(list(rossli_loc))
    elif isinstance(rossli_loc, str):
        if os.path.isdir(rossli_loc):
            files = sorted(glob.glob(os.path.join(rossli_loc, "*.hdf")) + glob.glob(os.path.join(rossli_loc, "*.HDF")))
        elif os.path.isfile(rossli_loc):
            files = [rossli_loc]
        else:
            raise FileNotFoundError(f"No file or directory exists at the specified rossli_loc path: {rossli_loc}")
    else:
        raise TypeError("rossli_loc must be a list or tuple of HDF file paths, a directory path, or a single file path.")
    if len(files) == 0:
        raise FileNotFoundError("No .hdf or .HDF files found in rossli_loc.")
    return files

def fill_nans_with_nearest(arr2d):
    """Fill missing cells with the nearest valid value in the 2D array."""
    if arr2d.ndim != 2:
        raise ValueError("fill_nans_with_nearest expects a 2D array.")
    mask = np.isnan(arr2d)
    if not np.any(mask):
        return arr2d
    valid = ~mask
    if not np.any(valid):
        raise ValueError("Nearest-neighbor filling requires at least one valid array element.")
    indices = ndimage.distance_transform_edt(mask, return_distances = False, return_indices = True)
    rows, cols = indices
    filled = arr2d.copy()
    filled[mask] = arr2d[rows[mask], cols[mask]]
    return filled

def _fill_nans_linear_then_nearest_2d(arr2d):
    """
    Fill gaps by linear interpolation, then
    fill remaining gaps by nearest neighbor.
    """
    ny, nx = arr2d.shape
    if not np.any(np.isnan(arr2d)):
        return arr2d
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    Xf = X.ravel()
    Yf = Y.ravel()
    V = arr2d.ravel()
    valid = np.isfinite(V)
    if np.sum(valid) == 0:
        raise ValueError("Cannot interpolate because the window contains no valid pixels.")
    if np.sum(valid) < 4:
        return fill_nans_with_nearest(arr2d)
    points = np.vstack((Xf[valid], Yf[valid])).T
    values = V[valid]
    points_all = np.vstack((Xf, Yf)).T
    V_lin = interpolate.griddata(points, values, points_all, method = "linear")
    nan_mask = np.isnan(V_lin)
    if np.any(nan_mask):
        V_near = interpolate.griddata(points, values, points_all, method = "nearest")
        V_lin[nan_mask] = V_near[nan_mask]
    return V_lin.reshape(ny, nx)

def save_brdf_txt_model(out_txt, brdf_arr, res_m, tempK):
    """
    Write a Ross-Li file for SHDOM surface type M.

    The input array uses (x, y, coefficient) order. The file uses one-based
    grid indices and horizontal spacing in kilometers.
    """
    Nx_out, Ny_out, nparam = brdf_arr.shape
    if nparam < 3:
        raise ValueError(f"The last dimension of brdf_arr must contain at least three coefficients. Got shape {brdf_arr.shape}.")
    delx_km = res_m / 1000.0
    dely_km = res_m / 1000.0
    with open(out_txt, "w") as f:
        f.write("M\n")
        f.write(f"{Nx_out} {Ny_out} {delx_km:.6f} {dely_km:.6f}\n")
        for iy in range(1, Ny_out + 1):
            for ix in range(1, Nx_out + 1):
                vals = brdf_arr[ix - 1, iy - 1, :3]
                fiso = float(vals[0])
                fvol = float(vals[1])
                fgeo = float(vals[2])
                if not np.isfinite(fiso):
                    fiso = 0.05
                if not np.isfinite(fvol):
                    fvol = 0.0
                if not np.isfinite(fgeo):
                    fgeo = 0.0
                fiso = max(0.0, min(1.0, fiso))
                fvol = max(-1.0, min(1.0, fvol))
                fgeo = max(-1.0, min(1.0, fgeo))
                f.write(f"{ix} {iy} {tempK:.1f} {fiso:.6f} {fvol:.6f} {fgeo:.6f}\n")
    print("Wrote SHDOM Ross-Li surface file:", out_txt)

def _lon_to_180(lon):
    """Wrap longitude in degrees into the interval [-180, 180)."""
    return ((np.asarray(lon, dtype = np.float64) + 180.0) % 360.0) - 180.0

def _parse_modis_date_from_cases_date(cases_date):
    """
    Parse the MODIS and CloudSat dates from the case identifier.

    Return the MODIS timestamp, year, month, day, and AYYYYDDD tag, followed by
    the CloudSat year, month, and day.
    """
    parts = str(cases_date).split("_")
    if "modis" not in parts:
        raise ValueError(f"Cannot parse MODIS date from cases_date: {cases_date}")
    modis_idx = parts.index("modis")
    if modis_idx + 1 >= len(parts):
        raise ValueError(f"Cannot parse MODIS date from cases_date: {cases_date}")
    modis_date_str = parts[modis_idx + 1]
    ss = modis_date_str.split(".")
    if len(ss) < 3:
        raise ValueError(f"Invalid MODIS date string: {modis_date_str}")
    year = ss[0]
    month = ss[1]
    day = ss[2]
    dt = datetime.date(int(year), int(month), int(day))
    date_tag = f"A{dt.year}{dt.strftime('%j')}"
    cloudsat_date = cases_date.split('_')[1]
    cloudsat_year = cloudsat_date.split('.')[0]
    cloudsat_month = cloudsat_date.split('.')[1]
    cloudsat_day = cloudsat_date.split('.')[2]
    return modis_date_str, year, month, day, date_tag, cloudsat_year, cloudsat_month, cloudsat_day

def _tile_tag_to_hv(tile_tag):
    """Convert a tile tag such as h10v05 to the index pair (10, 5)."""
    m = re.match(r"^h(\d{2})v(\d{2})$", tile_tag)
    if m is None:
        raise ValueError(f"Invalid MODIS tile tag: {tile_tag}")
    return int(m.group(1)), int(m.group(2))

def _modis_tile_from_latlon(lat, lon):
    """
    Map latitude and longitude arrays to MODIS sinusoidal tile indices h and v.

    Accept either longitude convention and preserve the input shape.
    """
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    R = 6371007.181
    tile_size = 1111950.5196666666
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    x = R * lon_rad * np.cos(lat_rad)
    y = R * lat_rad
    h = np.floor((x + 20015109.354) / tile_size).astype(np.int32)
    v = np.floor((10007554.677 - y) / tile_size).astype(np.int32)
    return h, v

def _get_needed_modis_tiles(lat, lon):
    """List the MODIS tiles containing grid points in the reconstructed domain."""
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    valid = (np.isfinite(lat) & np.isfinite(lon) & (lat >= -90.0) & (lat <= 90.0) & (lon >= -180.0) & (lon < 180.0))
    if not np.any(valid):
        raise ValueError("No valid lat/lon for MODIS tile calculation.")
    h, v = _modis_tile_from_latlon(lat[valid], lon[valid])
    valid_tile = (h >= 0) & (h <= 35) & (v >= 0) & (v <= 17)
    h = h[valid_tile]
    v = v[valid_tile]
    if h.size == 0:
        raise ValueError("No valid MODIS tile found from domain lat/lon.")
    tiles = sorted(set([f"h{hh:02d}v{vv:02d}" for hh, vv in zip(h, v)]))
    return tiles

def read_domain_latlon_for_brdf(cloud_loc):
    """
    Read the 200 by 200 geolocation grids from domain.nc.

    Reverse the x axis to match the SHDOM particle
    grid and wrap longitudes to [-180, 180).
    """
    domain_nc = os.path.join(cloud_loc, "domain.nc")
    with xr.open_dataset(domain_nc) as ds:
        lat = np.asarray(ds["lat"].values, dtype = np.float64)
        lon = np.asarray(ds["lon"].values, dtype = np.float64)
    if lat.shape != lon.shape:
        raise ValueError(f"Latitude and longitude shapes differ: lat={lat.shape}, lon={lon.shape}")
    if lat.shape != (200, 200):
        raise ValueError(f"Expected domain latitude and longitude arrays of shape (200, 200), got {lat.shape}.")
    lat = lat[::-1].copy()
    lon = _lon_to_180(lon)[::-1].copy()
    return lat, lon, domain_nc

def read_era5_bottom_temperature(cases_dic, era5_loc):
    """
    Use the along-track mean temperature at the lowest ERA5 profile level as
    the SHDOM surface temperature.
    """
    cases_date = cases_dic["date"]
    _, modis_year, modis_month, modis_day, _, cloudsat_year, cloudsat_month, cloudsat_day = _parse_modis_date_from_cases_date(cases_date)
    era5_path = os.path.join(era5_loc, cases_dic['name'], f'era5_{cases_date}.nc')
    if not os.path.exists(era5_path):
        raise FileNotFoundError(f"ERA5 file not found: {era5_path}")
    with xr.open_dataset(era5_path) as ds:
        t = np.asarray(ds["t"].values, dtype = np.float64)
    if t.ndim != 2:
        raise ValueError(f"Expected a 2D ERA5 temperature array (point, height), got shape {t.shape}.")
    if t.shape[1] < 1:
        raise ValueError(f"The ERA5 temperature array has no vertical levels: shape={t.shape}")
    tempK = float(np.nanmean(t[:, 0]))
    if not np.isfinite(tempK):
        raise ValueError(f"Invalid mean temperature at the lowest ERA5 level: {tempK}")
    return tempK, era5_path

def find_mcd43_files_for_domain(rossli_loc, date_tag, needed_tiles):
    """
    Match local MCD43A1 files to the MODIS date tag and required tiles.

    Return a mapping from each tile tag to its HDF path.
    """
    files = normalize_rossli_file_list(rossli_loc)
    needed_tiles = list(needed_tiles)
    file_candidates = {tile:[] for tile in needed_tiles}
    available_dates_by_tile = {}
    available_tiles = set()
    for f in files:
        try:
            h, v = read_hv(f)
            this_date_tag, _, _ = read_date(f)
        except Exception:
            continue
        tile_tag = f"h{h:02d}v{v:02d}"
        available_tiles.add(tile_tag)
        available_dates_by_tile.setdefault(tile_tag, set()).add(this_date_tag)
        if this_date_tag == date_tag and tile_tag in file_candidates:
            file_candidates[tile_tag].append(f)
    missing = [tile for tile in needed_tiles if len(file_candidates[tile]) == 0]
    if len(missing) > 0:
        msg = [f"Missing MCD43A1 files for {date_tag}. Required tiles: {needed_tiles}. Missing tiles: {missing}. Available tiles: {sorted(available_tiles)}"]
        for tile in missing:
            dates = sorted(available_dates_by_tile.get(tile, []))
            msg.append(f"{tile} available dates: {dates}")
        raise FileNotFoundError("\n".join(msg))
    file_by_tile = {}
    for tile, candidates in file_candidates.items():
        candidates = sorted(candidates)
        if len(candidates) > 1:
            print(f"Warning: Multiple files found for {date_tag} {tile}. Using the last file in the sorted list below.")
            for p in candidates:
                print("  ", os.path.basename(p))
        file_by_tile[tile] = candidates[-1]
    return file_by_tile

def latlon_to_modis_tile_pixel_array(lat, lon, h, v, nrow = 2400, ncol = 2400):
    """
    Return fractional row and column coordinates within one MODIS tile, along
    with the pixel size in meters.
    """
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    x, y = latlon_to_modis_sinusoidal(lat, lon)
    x_min, x_max, y_min, y_max = modis_tile_bounds(h, v)
    pixel_size_m = (x_max - x_min) / float(ncol)
    col = (x - x_min) / pixel_size_m - 0.5
    row = (y_max - y) / pixel_size_m - 0.5
    return row, col, pixel_size_m

def sample_brdf_to_domain_grid(file_by_tile, lat, lon, modis_band, valid_threshold = 0.0):
    """
    Sample MCD43A1 coefficients on the CPDN grid in (x, y) order.

    Use bilinear interpolation for the three BRDF coefficients and
    nearest-neighbor sampling for quality flags. Return the coefficient array,
    flag grid, and sampling diagnostics.
    """
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    if lat.shape != lon.shape:
        raise ValueError(f"Latitude and longitude shapes differ: lat={lat.shape}, lon={lon.shape}")
    if lat.ndim != 2:
        raise ValueError(f"Expected 2D latitude and longitude arrays, got lat.shape={lat.shape}.")
    Nx, Ny = lat.shape
    valid_coord = (np.isfinite(lat) & np.isfinite(lon) & (lat >= -90.0) & (lat <= 90.0) & (lon >= -180.0) & (lon < 180.0))
    if not np.any(valid_coord):
        raise ValueError("No valid latitude and longitude pairs found in the domain.")
    h_all = np.full(lat.shape, -999, dtype = np.int32)
    v_all = np.full(lat.shape, -999, dtype = np.int32)
    h_valid, v_valid = _modis_tile_from_latlon(lat[valid_coord], lon[valid_coord])
    h_all[valid_coord] = h_valid
    v_all[valid_coord] = v_valid
    valid_tile_coord = (valid_coord & (h_all >= 0) & (h_all <= 35) & (v_all >= 0) & (v_all <= 17))
    if not np.any(valid_tile_coord):
        raise ValueError("No domain grid points fall within the valid MODIS tile range.")
    sampled = np.full((Nx, Ny, 3), np.nan, dtype = np.float32)
    qa_out = np.full((Nx, Ny), -999, dtype = np.int16)
    tile_diag = {}
    pixel_size_by_tile = {}
    for tile_tag, brdf_path in file_by_tile.items():
        h, v = _tile_tag_to_hv(tile_tag)
        tile_mask = valid_tile_coord & (h_all == h) & (v_all == v)
        n_target = int(np.sum(tile_mask))
        if n_target == 0:
            print(f"Skipping {tile_tag} because it contains no domain grid points.")
            continue
        print(f"Processing {tile_tag}: target pixels={n_target}, file={os.path.basename(brdf_path)}")
        arr0, attrs0, sname = read_rossli(brdf_path, modis_band)
        brdf_arr = read_mask(arr0, attrs0)
        brdf_arr = ensure_shape(brdf_arr)
        qa, qa_attrs, qa_name = read_qa(brdf_path, modis_band)
        if qa.shape != brdf_arr.shape[:2]:
            raise ValueError(f"{tile_tag}: QA array shape {qa.shape} differs from the BRDF spatial dimensions {brdf_arr.shape[:2]}.")
        ny_src, nx_src, nparam = brdf_arr.shape
        qa0_mask = qa == 0
        qa1_mask = qa == 1
        qa_valid_mask = qa0_mask | qa1_mask
        print(f"  SDS: {sname}, shape={brdf_arr.shape}")
        print(f"  QA SDS: {qa_name}, shape={qa.shape}")
        print(f"  Fraction of tile pixels with QA=0: {np.mean(qa0_mask):.3f}")
        print(f"  Fraction of tile pixels with QA=1: {np.mean(qa1_mask):.3f}")
        print(f"  Fraction of tile pixels with QA=0 or 1: {np.mean(qa_valid_mask):.3f}")
        row, col, pixel_size_m = latlon_to_modis_tile_pixel_array(lat[tile_mask], lon[tile_mask], h, v, nrow = ny_src, ncol = nx_src)
        pixel_size_by_tile[tile_tag] = float(pixel_size_m)
        outside = ((row < -0.5) | (row > ny_src - 0.5) | (col < -0.5) | (col > nx_src - 0.5))
        outside_fraction = float(np.mean(outside))
        if outside_fraction > 0:
            print(f"  Warning: {tile_tag} has target grid points outside its bounds (fraction={outside_fraction:.4f}).")
        qa_sample = ndimage.map_coordinates(qa.astype(np.float32), [row, col], order = 0, mode = "nearest").astype(np.int16)
        qa_out[tile_mask] = qa_sample
        qa_sample_valid = (qa_sample == 0) | (qa_sample == 1)
        qa_sample_valid_fraction = float(np.mean(qa_sample_valid))
        print(f"  Fraction of sampled grid points with QA=0 or 1: {qa_sample_valid_fraction:.3f}")
        arr_for_sample = brdf_arr.copy()
        arr_for_sample[~qa_valid_mask, :] = np.nan
        for ip in range(3):
            plane = arr_for_sample[:, :, ip]
            vals = ndimage.map_coordinates(plane, [row, col], order = 1, mode = "nearest").astype(np.float32)
            out_plane = sampled[:, :, ip]
            out_plane[tile_mask] = vals
            sampled[:, :, ip] = out_plane
        tile_diag[tile_tag] = {
            "file":str(brdf_path),
            "n_target":n_target,
            "tile_qa0_fraction":float(np.mean(qa0_mask)),
            "tile_qa1_fraction":float(np.mean(qa1_mask)),
            "tile_qa_valid_fraction":float(np.mean(qa_valid_mask)),
            "domain_qa_valid_fraction":qa_sample_valid_fraction,
            "outside_fraction":outside_fraction}
    domain_qa_valid = (qa_out == 0) | (qa_out == 1)
    domain_qa_valid_fraction = float(np.mean(domain_qa_valid[valid_tile_coord]))
    print(f"Fraction of all domain grid points with QA=0 or 1: {domain_qa_valid_fraction:.3f}")
    if domain_qa_valid_fraction < float(valid_threshold):
        raise ValueError(f"The domain fraction with QA=0 or 1 ({domain_qa_valid_fraction:.3f}) is below valid_threshold={valid_threshold}.")
    fill_diag = {}
    for ip, pname in enumerate(["f_iso", "f_vol", "f_geo"]):
        plane = sampled[:, :, ip]
        nan_before = float(np.mean(~np.isfinite(plane)))
        if np.any(~np.isfinite(plane)):
            plane = _fill_nans_linear_then_nearest_2d(plane)
        nan_after = float(np.mean(~np.isfinite(plane)))
        sampled[:, :, ip] = plane.astype(np.float32)
        fill_diag[pname] = {"nan_fraction_before_fill":nan_before, "nan_fraction_after_fill":nan_after}
        print(f"{pname}: NaN before fill={nan_before:.4f}, after fill={nan_after:.4f}")
    info = {"target_Nx":int(Nx), "target_Ny":int(Ny), "domain_qa_valid_fraction":domain_qa_valid_fraction, "tile_diag":tile_diag, "fill_diag":fill_diag, "pixel_size_by_tile":pixel_size_by_tile}
    return sampled.astype(np.float32), qa_out, info

def save_brdf_nc_model(out_nc, brdf_arr, lat, lon, qa_out, band, wavelength, res_m, tempK, cases_dic, date_tag, file_by_tile, era5_path, domain_path, info):
    """
    Save the gridded Ross-Li coefficients,
    quality flags, and metadata to NetCDF.
    """
    lat = np.asarray(lat, dtype = np.float32)
    lon = _lon_to_180(lon).astype(np.float32)
    qa_out = np.asarray(qa_out, dtype = np.int16)
    Nx, Ny, nparam = brdf_arr.shape
    if nparam < 3:
        raise ValueError(f"The last dimension of brdf_arr must contain at least three coefficients. Got shape {brdf_arr.shape}.")
    source_files = [os.path.basename(file_by_tile[tile]) for tile in sorted(file_by_tile.keys())]
    source_tiles = sorted(file_by_tile.keys())
    ds = xr.Dataset(
        data_vars = {
            "brdf":(("x", "y", "parameter"), brdf_arr.astype(np.float32)),
            "lat":(("x", "y"), lat),
            "lon":(("x", "y"), lon),
            "qa":(("x", "y"), qa_out)},
        coords = {
            "x":np.arange(Nx),
            "y":np.arange(Ny),
            "parameter":["f_iso", "f_vol", "f_geo"]},
        attrs = {
            "case_name":str(cases_dic.get("name", "")),
            "case_date":str(cases_dic.get("date", "")),
            "mcd43_date_tag":str(date_tag),
            "band":int(band),
            "wavelength_um":float(wavelength),
            "res_m":float(res_m),
            "x_m":float(Nx * res_m),
            "y_m":float(Ny * res_m),
            "center_lat":float(np.nanmean(lat)),
            "center_lon":float(np.nanmean(lon)),
            "lat_min":float(np.nanmin(lat)),
            "lat_max":float(np.nanmax(lat)),
            "lon_min":float(np.nanmin(lon)),
            "lon_max":float(np.nanmax(lon)),
            "surface_temperature_K":float(tempK),
            "needed_tiles":",".join(source_tiles),
            "source_brdf_files":";".join(source_files),
            "domain_qa_valid_fraction":float(info["domain_qa_valid_fraction"]),
            "era5_path":str(era5_path),
            "domain_path":str(domain_path),
            "note":"Model cloud grid uses dimensions (x,y,z). BRDF/lat/lon are saved as (x,y). Axis=0 was flipped to match part.txt."})
    ds.to_netcdf(out_nc)
    print("Wrote NetCDF file:", out_nc)

def get_brdf_land(cases_dic, rossli_loc, cloud_loc, era5_loc, wavelength, res, brdf_loc, valid_threshold):
    """
    Prepare the land surface for SHDOM from local MCD43A1 tiles.

    Read grid coordinates from cloud_loc/domain.nc and temperatures from
    era5_loc/<case>/era5_<case_identifier>.nc. Use the MODIS band closest to
    wavelength in micrometers. The grid spacing res is in meters.

    The minimum fraction of grid cells with QA 0 or 1 is valid_threshold. Write
    the SHDOM surface file brdf.txt and the diagnostic file brdf.nc in
    brdf_loc. Return the sampled coefficients and diagnostics.
    """
    os.makedirs(brdf_loc, exist_ok = True)
    cases_name = cases_dic["name"]
    cases_date = cases_dic["date"]
    print("=" * 80)
    print(f"Generate Ross-Li BRDF for case: {cases_name}")
    print(f"cases_date: {cases_date}")
    print(f"cloud_loc: {cloud_loc}")
    print(f"rossli_loc: {rossli_loc}")
    print(f"brdf_loc: {brdf_loc}")
    lat, lon, domain_path = read_domain_latlon_for_brdf(cloud_loc)
    print(f"domain lat/lon shape: {lat.shape}")
    print(f"domain lat range: {np.nanmin(lat):.6f} ~ {np.nanmax(lat):.6f}")
    print(f"domain lon range: {np.nanmin(lon):.6f} ~ {np.nanmax(lon):.6f}")
    print("Reversed the domain latitude and longitude arrays along axis 0 to match get_part().")
    tempK, era5_path = read_era5_bottom_temperature(cases_dic, era5_loc)
    print(f"ERA5 file: {era5_path}")
    print(f"surface TEMP from ERA5 t[:,0] mean: {tempK:.3f} K")
    _, modis_year, modis_month, modis_day, date_tag, cloudsat_year, cloudsat_month, cloudsat_day = _parse_modis_date_from_cases_date(cases_date)
    print(f"MODIS date: {modis_year}.{modis_month}.{modis_day}")
    print(f"MCD43A1 date tag: {date_tag}")
    modis_band = map_band([float(wavelength)])[0]
    print(f"wavelength={float(wavelength):.6f} um -> MODIS Band {modis_band}")
    needed_tiles = _get_needed_modis_tiles(lat, lon)
    print(f"needed MODIS tiles: {needed_tiles}")
    file_by_tile = find_mcd43_files_for_domain(rossli_loc = rossli_loc, date_tag = date_tag, needed_tiles = needed_tiles,)
    print("selected MCD43A1 files:")
    for tile in sorted(file_by_tile.keys()):
        print(f"  {tile}: {os.path.basename(file_by_tile[tile])}")
    sampled_brdf, qa_out, info = sample_brdf_to_domain_grid(file_by_tile = file_by_tile, lat = lat, lon = lon, modis_band = modis_band, valid_threshold = valid_threshold)
    info["case_name"] = cases_name
    info["case_date"] = cases_date
    info["date_tag"] = date_tag
    info["modis_band"] = int(modis_band)
    info["wavelength_um"] = float(wavelength)
    info["res_m"] = float(res)
    info["surface_temperature_K"] = float(tempK)
    info["needed_tiles"] = needed_tiles
    info["source_files"] = file_by_tile
    for ip, pname in enumerate(["f_iso", "f_vol", "f_geo"]):
        vv = sampled_brdf[:, :, ip]
        print(f"{pname}: min={np.nanmin(vv):.4f}, mean={np.nanmean(vv):.4f}, p95={np.nanpercentile(vv, 95):.4f}, max={np.nanmax(vv):.4f}")
    out_nc = os.path.join(brdf_loc, "brdf.nc")
    out_txt = os.path.join(brdf_loc, "brdf.txt")
    save_brdf_nc_model(out_nc = out_nc, brdf_arr = sampled_brdf, lat = lat, lon = lon, qa_out = qa_out, band = modis_band, wavelength = float(wavelength), res_m = float(res), tempK = tempK, \
                       cases_dic = cases_dic, date_tag = date_tag, file_by_tile = file_by_tile, era5_path = era5_path, domain_path = domain_path, info = info)
    save_brdf_txt_model(out_txt = out_txt, brdf_arr = sampled_brdf, res_m = float(res), tempK = tempK)
    print("Generated Ross-Li BRDF inputs for the land surface.")
    print("SHDOM surface file:", out_txt)
    print("Diagnostic NetCDF file:", out_nc)
    print("=" * 80)
    return sampled_brdf, info

def save_brdf_txt_sea_model(out_txt, temp_arr, wind_arr, pigment_arr, res_m):
    """
    Write an ocean file for SHDOM surface type O.

    Each row gives the one-based x and y indices, temperature, wind speed, and
    pigment concentration in the same grid order as the particle file.
    """
    temp_arr = np.asarray(temp_arr, dtype = np.float64)
    wind_arr = np.asarray(wind_arr, dtype = np.float64)
    pigment_arr = np.asarray(pigment_arr, dtype = np.float64)
    if temp_arr.shape != wind_arr.shape or temp_arr.shape != pigment_arr.shape:
        raise ValueError(f"Temperature, wind speed, and pigment concentration shapes differ: temp={temp_arr.shape}, wind={wind_arr.shape}, pigment={pigment_arr.shape}")
    if temp_arr.ndim != 2:
        raise ValueError(f"Expected 2D OceanBRDF surface arrays, got shape {temp_arr.shape}.")
    Nx_out, Ny_out = temp_arr.shape
    delx_km = float(res_m) / 1000.0
    dely_km = float(res_m) / 1000.0
    with open(out_txt, "w") as f:
        f.write("O\n")
        f.write(f"{Nx_out} {Ny_out} {delx_km:.6f} {dely_km:.6f}\n")
        for iy in range(1, Ny_out + 1):
            for ix in range(1, Nx_out + 1):
                temp = float(temp_arr[ix - 1, iy - 1])
                wind = float(wind_arr[ix - 1, iy - 1])
                pigment = float(pigment_arr[ix - 1, iy - 1])
                if not np.isfinite(temp):
                    temp = 288.0
                if not np.isfinite(wind):
                    wind = 5.0
                if not np.isfinite(pigment):
                    pigment = 0.0
                wind = max(0.25, wind)
                pigment = max(0.0, pigment)
                f.write(f"{ix} {iy} {temp:.1f} {wind:.2f} {pigment:.6f}\n")
    print("Wrote SHDOM OceanBRDF surface file:", out_txt)

def save_brdf_nc_sea_model(out_nc, lat, lon, temp_arr, wind_arr, pigment_arr, cases_dic, wavelength, res_m, era5_path, domain_path):
    """
    Save the ocean surface inputs and coordinates to NetCDF.

    The fields describe temperature, wind speed, and pigment concentration.
    """
    lat = np.asarray(lat, dtype = np.float32)
    lon = _lon_to_180(lon).astype(np.float32)
    temp_arr = np.asarray(temp_arr, dtype = np.float32)
    wind_arr = np.asarray(wind_arr, dtype = np.float32)
    pigment_arr = np.asarray(pigment_arr, dtype = np.float32)
    if lat.shape != temp_arr.shape or lon.shape != temp_arr.shape:
        raise ValueError(f"Latitude, longitude, and temperature shapes differ: lat={lat.shape}, lon={lon.shape}, temp={temp_arr.shape}")
    Nx, Ny = temp_arr.shape
    ds = xr.Dataset(
        data_vars = {"lat":(("x", "y"), lat), "lon":(("x", "y"), lon), "surface_temperature":(("x", "y"), temp_arr), "wind_speed":(("x", "y"), wind_arr), "pigment":(("x", "y"), pigment_arr)},
        coords = {"x":np.arange(Nx), "y":np.arange(Ny)},
        attrs = {
            "case_name":str(cases_dic.get("name", "")),
            "case_date":str(cases_dic.get("date", "")),
            "surface_type":"OceanBRDF",
            "wavelength_um":float(wavelength),
            "res_m":float(res_m),
            "x_m":float(Nx * res_m),
            "y_m":float(Ny * res_m),
            "center_lat":float(np.nanmean(lat)),
            "center_lon":float(np.nanmean(lon)),
            "lat_min":float(np.nanmin(lat)),
            "lat_max":float(np.nanmax(lat)),
            "lon_min":float(np.nanmin(lon)),
            "lon_max":float(np.nanmax(lon)),
            "surface_temperature_K_mean":float(np.nanmean(temp_arr)),
            "wind_speed_m_s_mean":float(np.nanmean(wind_arr)),
            "pigment_mg_m3_mean":float(np.nanmean(pigment_arr)),
            "era5_path":str(era5_path),
            "domain_path":str(domain_path),
            "note":"OceanBRDF input parameters. Model grid uses dimensions (x,y). Axis=0 was flipped by read_domain_latlon_for_brdf() to match part.txt."})
    ds.to_netcdf(out_nc)
    print("Wrote OceanBRDF parameters to NetCDF:", out_nc)

def get_brdf_sea(cases_dic, cloud_loc, era5_loc, wavelength, res, brdf_loc, wind_speed = 5.0, pigment = 0.0):
    """
    Prepare the SHDOM ocean surface inputs for the reconstructed grid.

    Use the mean temperature at the lowest ERA5 profile level, a uniform wind
    speed in m s^-1, and a uniform pigment concentration in mg m^-3. The
    defaults are 5 m s^-1 and 0 mg m^-3.

    Write the surface inputs to brdf.txt and the diagnostic fields to brdf.nc.
    The wavelength in micrometers is recorded in the NetCDF metadata.
    """
    os.makedirs(brdf_loc, exist_ok = True)
    cases_name = cases_dic["name"]
    cases_date = cases_dic["date"]
    print("=" * 80)
    print(f"Generate OceanBRDF surface file for case: {cases_name}")
    print(f"cases_date: {cases_date}")
    print(f"cloud_loc: {cloud_loc}")
    print(f"brdf_loc: {brdf_loc}")
    print(f"wavelength={float(wavelength):.6f} um")
    print(f"wind_speed={float(wind_speed):.2f} m/s")
    print(f"pigment={float(pigment):.6f} mg/m3")
    lat, lon, domain_path = read_domain_latlon_for_brdf(cloud_loc)
    print(f"domain lat/lon shape: {lat.shape}")
    print(f"domain lat range: {np.nanmin(lat):.6f} ~ {np.nanmax(lat):.6f}")
    print(f"domain lon range: {np.nanmin(lon):.6f} ~ {np.nanmax(lon):.6f}")
    print("Reversed the domain latitude and longitude arrays along axis 0 to match get_part().")
    tempK, era5_path = read_era5_bottom_temperature(cases_dic, era5_loc)
    print(f"ERA5 file: {era5_path}")
    print(f"surface TEMP from ERA5 t[:,0] mean: {tempK:.3f} K")
    Nx, Ny = lat.shape
    temp_arr = np.full((Nx, Ny), float(tempK), dtype = np.float32)
    wind_arr = np.full((Nx, Ny), float(wind_speed), dtype = np.float32)
    pigment_arr = np.full((Nx, Ny), float(pigment), dtype = np.float32)
    print(f"OceanBRDF grid shape: Nx={Nx}, Ny={Ny}")
    print(f"TEMP: mean={np.nanmean(temp_arr):.3f} K")
    print(f"WIND_SPEED: mean={np.nanmean(wind_arr):.3f} m/s")
    print(f"PIGMENT: mean={np.nanmean(pigment_arr):.6f} mg/m3")
    out_txt = os.path.join(brdf_loc, "brdf.txt")
    out_nc = os.path.join(brdf_loc, "brdf.nc")
    save_brdf_txt_sea_model(out_txt = out_txt, temp_arr = temp_arr, wind_arr = wind_arr, pigment_arr = pigment_arr, res_m = float(res),)
    save_brdf_nc_sea_model(out_nc = out_nc, lat = lat, lon = lon, temp_arr = temp_arr, wind_arr = wind_arr, pigment_arr = pigment_arr, \
                           cases_dic = cases_dic, wavelength = float(wavelength), res_m = float(res), era5_path = era5_path, domain_path = domain_path)
    info = {
        "case_name":cases_name,
        "case_date":cases_date,
        "surface_type":"OceanBRDF",
        "wavelength_um":float(wavelength),
        "res_m":float(res),
        "target_Nx":int(Nx),
        "target_Ny":int(Ny),
        "surface_temperature_K":float(tempK),
        "wind_speed_m_s":float(wind_speed),
        "pigment_mg_m3":float(pigment),
        "era5_path":str(era5_path),
        "domain_path":str(domain_path),
        "out_txt":str(out_txt),
        "out_nc":str(out_nc)}
    print("Generated OceanBRDF inputs for the ocean surface.")
    print("SHDOM surface file:", out_txt)
    print("Diagnostic NetCDF file:", out_nc)
    print("=" * 80)
    return info

def _save_tcsh(ipflag, sza, saa, waveband, core_num, tcsh_loc, rte_loc, shdom_loc, part_loc, brdf_loc, scat_loc, prop_loc, cmd_list, file_name):
    # Include nadir once and sample azimuths at each oblique viewing angle.
    def _build_view_list():
        view_list = [(0.0, None)]
        for vza in np.arange(10, 80.1, 10):
            for vaa in np.arange(10, 360.1, 10):
                view_list.append((float(vza), float(vaa)))
        return view_list
    def _split_view_list(view_list, chunk_size = 80):
        chunk_list = []
        for start_idx in range(0, len(view_list), chunk_size):
            end_idx = min(start_idx + chunk_size, len(view_list))
            chunk_list.append({'chunk_id':len(chunk_list), 'start_idx':start_idx, 'end_idx':end_idx, 'view_list':view_list[start_idx:end_idx]})
        return chunk_list
    def _make_routparm(view_list_chunk, saa, z_toa = 18.96, dx_out = 1.0, dy_out = 1.0, x_offset = 0.0, y_offset = 0.0):
        angle_terms = []
        for vza_i, vaa_i in view_list_chunk:
            mu_view = np.cos(np.deg2rad(vza_i))
            if vaa_i is None:
                phi_view = 0.0
            else:
                phi_view = (float(saa) + float(vaa_i)) % 360.0
            angle_terms.append(f'{mu_view:.6f} {phi_view:.3f}')
        routparm = (f'{z_toa:.3f} {dx_out:.3f} {dy_out:.3f} {x_offset:.3f} {y_offset:.3f} {len(view_list_chunk)} ' + ' '.join(angle_terms))
        return routparm
    full_view_list = _build_view_list()
    view_chunk_list = _split_view_list(full_view_list, chunk_size = 80)
    routparm_list = []
    for chunk in view_chunk_list:
        routparm_i = _make_routparm(view_list_chunk = chunk['view_list'], saa = saa, z_toa = 18.96, dx_out = 1.0, dy_out = 1.0, x_offset = 0.0, y_offset = 0.0)
        routparm_list.append(routparm_i)
    routparm_set_text = '\n'.join([f'set Routparm{i}="{routparm_i}"' for i, routparm_i in enumerate(routparm_list)])
    r_output_text = '\n'.join([f'    R "$Routparm{i}" ${{outbase}}_toa_radiance_{i:03d} \\' for i in range(len(routparm_list))])
    n_output = len(routparm_list) + 1
    wavelen = float(waveband[2])  # Micrometers
    raylcoef = 2.97e-4 * wavelen ** (-4.15 + 0.2 * wavelen)
    with open(tcsh_loc + f'/{file_name}.sh', 'w') as file:
        file.write(f'''#!/bin/csh
set AWK=awk
set BIN = {shdom_loc}
set inputfile = {part_loc + '/part.txt'}                   # Particle properties for liquid water and ice
set BRDF = {brdf_loc + '/brdf.txt'}                        # Land or ocean surface file
set SCAT = {scat_loc}                                      # Scattering tables
set PROP = {prop_loc}                                      # Optical property files
set OUT = {rte_loc}                                        # SHDOM output directory
set MakeMieTable = {cmd_list[0]}
set MakeIceTable = {cmd_list[1]}
set MakePropertyFile = {cmd_list[2]}
set RunSHDOM = {cmd_list[3]}
set wavelen1 = {waveband[0]}                               # Lower and upper wavelengths and central wavelength in micrometers
set wavelen2 = {waveband[1]}
set wavelen = {waveband[2]}

# ==============================================================
# 1. Build the liquid water scattering table.
# ==============================================================
if ($MakeMieTable) then
  echo "==== 1. Generating the scattering table for liquid water droplets ===="
  set outfile = "lwc_scat"
  set partype = "W"                         # Water droplets
  set distflag = G                          # Gamma size distribution
  set alpha = 7                             # Gamma shape parameter
  set Nretab=30                             # Number of effective radii
  set Sretab=1; set Eretab=30               # Effective radius range in micrometers
  set maxradius=75                          # Maximum droplet radius in micrometers
  set avgflag=C                             # C uses the central wavelength. A averages over the band.
  set deltawave=0.003                       # Wavelength step for band averaging in micrometers
  cd $SCAT
  if ($avgflag == "A") then
    ${{BIN}}/put "$wavelen1 $wavelen2" $partype $avgflag $deltawave $distflag $alpha \\
      "$Nretab $Sretab $Eretab" $maxradius $outfile | ${{BIN}}/make_mie_table
  else
    ${{BIN}}/put "$wavelen1 $wavelen2" $partype $avgflag $distflag $alpha \\
      "$Nretab $Sretab $Eretab" $maxradius $outfile | ${{BIN}}/make_mie_table
  endif
endif

# ==============================================================
# 2. Build the ice scattering table.
# ==============================================================
if ($MakeIceTable) then
    echo "==== 2. Generating the scattering table for ice crystals ===="
  foreach iceshape (5)                            # Ice habit 5 is a rough aggregate.
    set outfile = "iwc_${{iceshape}}_scat"
    set alpha = 2                                 # Gamma shape parameter
    set Nretab = 30                               # Number of effective radii
    set Sretab=5; set Eretab=120                  # Effective radius range in micrometers
    set ICESCATDB = "$BIN/sw_ice_scatter.db"
    cd $SCAT
    ${{BIN}}/put $ICESCATDB "$wavelen1 $wavelen2" $iceshape \\
      "$Nretab $Sretab $Eretab" $alpha $outfile | ${{BIN}}/make_ice_table
  end
endif

# ==============================================================
# 3. Generate optical properties for the cloud grid.
# ==============================================================
if ($MakePropertyFile) then
    echo "==== 3. Generating the optical property file ===="
  cp -r $inputfile $PROP/part
  cp -r $SCAT/lwc_scat   $PROP/lwc_scat
  cp -r $SCAT/iwc_5_scat $PROP/iwc_5_scat
  cd $PROP
  set prpfile = "prop"
  set scatfiles = ("lwc_scat" "iwc_5_scat")
  set scattypes = (1 2)  # Liquid water and ice, in scattering table order
  set maxnewphase=9999       # Maximum number of new phase functions
  set asymtol=0.02           # Asymmetry parameter tolerance
  set fracphasetol=0.2       # Fractional tolerance for phase functions
  # Use the Rayleigh scattering coefficient at the central wavelength.
  set raylcoef={raylcoef:.8e}
  set Nzother=0
  set ZTother=()
  ${{BIN}}/put $#scatfiles $scatfiles "$scattypes" "part" \\
      $maxnewphase $asymtol $fracphasetol $raylcoef \\
      $Nzother $ZTother $prpfile  | ${{BIN}}/propgen
 rm -rf $PROP/part
 rm -rf $PROP/lwc_scat
 rm -rf $PROP/iwc_5_scat
endif

# ==============================================================
# 4. Solve the solar radiative transfer problem with SHDOM.
# ==============================================================
if ($RunSHDOM) then
  echo "==== 4. Starting the SHDOM radiative transfer calculation. Log: '{rte_loc}/out.log' ===="
  cp -r $PROP/prop $OUT/prop
  cp -r $BRDF $OUT/brdf
  cd $OUT
  set prpfile = "prop"
  set brdffile = "brdf"
  set outbase = "out"
  set OutFileNC = "out.nc"
  set mu0={np.cos(np.deg2rad(sza))};  set phi0={saa};           # Cosine of the solar zenith angle and solar azimuth in degrees
  set flux0=1.0
  set Nmu=16;  set Nphi=32                                      # Polar and azimuthal quadrature counts
  set BCflag={0 if ipflag == '0' else 0};  set IPflag={ipflag};   set DeltaM=T            # Periodic boundaries and delta-M scaling in both RT modes
  set splitacc={0 if ipflag == '0' else 0};  set shacc=0.003    # Grid splitting and spherical harmonic tolerances
  set solacc=1.0E-4;  set accel=T;   set maxiter=200            # Convergence tolerance, acceleration, and iteration limit
  set MAX_TOTAL_MB = 20000                                      # Memory budget in MB for four-byte real values
  set ADAPT_GRID_FACTOR = {1 if ipflag == '0' else 1}
  set NUM_SH_TERM_FACTOR = 1.0
  set CELL_TO_POINT_RATIO = 1.5
  set Foutparm="1"    # Flux output format
  {routparm_set_text}                                     # Upwelling radiance at the domain top, 18.96 km
  # Read the base grid dimensions from the property file.
  set Nx=`$AWK 'BEGIN {{getline; getline; print $1;}}' $prpfile`
  set Ny=`$AWK 'BEGIN {{getline; getline; print $2;}}' $prpfile`
  set Nz=`$AWK 'BEGIN {{getline; getline; print $3;}}' $prpfile`
  set savefile = NONE
  set runname = "${{outbase}}"

  ${{BIN}}/put $runname $prpfile $brdffile NONE NONE $savefile \\
  "$Nx $Ny $Nz" "$Nmu $Nphi" \\
  $BCflag $IPflag $DeltaM P S "$flux0 $mu0 $phi0" 0.0 $wavelen \\
  "$splitacc $shacc" "$accel $solacc $maxiter" \\
  {n_output} \\
{r_output_text}
    F $Foutparm ${{outbase}}_flux \\
    "${{OutFileNC}}" \\
  $MAX_TOTAL_MB $ADAPT_GRID_FACTOR $NUM_SH_TERM_FACTOR $CELL_TO_POINT_RATIO \\
  >! ${{runname}}.inp

  mpirun -np {core_num} ${{BIN}}/shdom90 < ${{runname}}.inp >&! ${{runname}}.log
  echo "Parallel calculation complete. Output directory: {rte_loc}"
rm -rf $OUT/prop
rm -rf $OUT/brdf
endif
''')

def run_one_prop(pack_list):
    task_pack = pack_list[0]
    loc_pack = pack_list[1]
    (waveband, saa, ipflag, sza, core_num, _, shdom_loc) = task_pack
    (tcsh_loc, part_loc, brdf_loc, scat_loc, prop_loc, out_loc, _) = loc_pack
    _save_tcsh(ipflag, sza, saa, waveband, core_num, tcsh_loc, out_loc, shdom_loc, part_loc, brdf_loc, scat_loc, prop_loc, [1, 1, 1, 0], 'run_prop')
    cmd = f'tcsh {tcsh_loc}/run_prop.sh'
    ret = os.system(cmd)
    if ret != 0:
        raise RuntimeError(f'SHDOM command failed: {cmd}')

def run_prop(prop_config_list, num_workers):
    with multiprocessing.Pool(processes = num_workers) as pool:
        pool.map(run_one_prop, prop_config_list)

def run_one_rte(pack_list):
    task_pack = pack_list[0]
    loc_pack = pack_list[1]
    (waveband, saa, ipflag, sza, core_num, _, shdom_loc) = task_pack
    (tcsh_loc, part_loc, brdf_loc, scat_loc, prop_loc, out_loc, dsr_loc) = loc_pack
    rte_loc = out_loc + f'/IPflag{ipflag}_SZA{sza}'
    os.makedirs(rte_loc, exist_ok = True)
    _save_tcsh(ipflag, sza, saa, waveband, core_num, tcsh_loc, rte_loc, shdom_loc, part_loc, brdf_loc, scat_loc, prop_loc, [0, 0, 0, 1], f'run_rte_ipflag{ipflag}_sza{sza}')
    cmd = f'tcsh {tcsh_loc}/run_rte_ipflag{ipflag}_sza{sza}.sh'
    ret = os.system(cmd)
    if ret != 0:
        raise RuntimeError(f'SHDOM command failed: {cmd}')
    dsr = np.array(xr.open_dataset(rte_loc + '/out.nc')['fluxDown_Bottom']).T
    dsr = xr.Dataset({'dsr':(('x', 'y'), dsr)}, coords = {'x':np.arange(dsr.shape[0]), 'y':np.arange(dsr.shape[1])})
    dsr.to_netcdf(dsr_loc + f'/dsr_ipflag{ipflag}_sza{sza}.nc')

def run_rte(rte_config_list, num_workers):
    with multiprocessing.Pool(processes = num_workers) as pool:
        pool.map(run_one_rte, rte_config_list)

def rte(era5_loc, save_loc, shdom_loc):
    cases_dic_list = [{'name':'Case1', 'date':'cloudsat_2010.03.18.16.58_modis_2010.03.18.17.35_lat_-33_lon_309_1', 'center_lat_list':[-37]}, \
                      {'name':'Case2', 'date':'cloudsat_2010.06.01.03.27_modis_2010.06.01.04.25_lat_40_lon_134_1', 'center_lat_list':[44]}]
    prop_config_list = []
    rte_config_list = []
    for cases_dic in cases_dic_list:
        center_lat_list = cases_dic['center_lat_list']
        for center_lat in center_lat_list:
            cases_name = cases_dic['name']
            if cases_name == 'Case1':
                surface = 'sea'
            elif cases_name == 'Case2':
                surface = 'land'
            else:
                surface = os.path.basename(cases_name).split('_', 1)[0]
            cloud_loc = save_loc + f'/Concat/{cases_name}/Lat_{center_lat:.2f}'
            rossli_loc = save_loc + f'/RossLi/{cases_name}/Lat_{center_lat:.2f}'
            print(cases_name)
            tcsh_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/Tcsh'
            part_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/Part'
            brdf_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/BRDF'
            scat_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/Scat'
            prop_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/Prop'
            out_loc = save_loc + f'/RTE/{cases_name}/Lat_{center_lat:.2f}/Out'
            dsr_loc = save_loc + f'/DSR/{cases_name}/Lat_{center_lat:.2f}'
            os.makedirs(tcsh_loc, exist_ok = True)
            os.makedirs(part_loc, exist_ok = True)
            os.makedirs(brdf_loc, exist_ok = True)
            os.makedirs(scat_loc, exist_ok = True)
            os.makedirs(prop_loc, exist_ok = True)
            os.makedirs(out_loc, exist_ok = True)
            os.makedirs(dsr_loc, exist_ok = True)
            waveband = [0.45, 0.49, 0.47]
            saa = 0
            ipflag_list = ['3', '0']
            sza_list = [0, 10, 20, 30, 40, 50, 60, 70, 80]
            if len(os.listdir(dsr_loc)) == (len(ipflag_list) * len(sza_list)):
                print(f'exists: case={cases_name}, center_lat={center_lat:.3f}, surface={surface}')
                continue
            if (surface == 'land') and (os.path.exists(rossli_loc) == False):
                print(f'rossli missing: case={cases_name}, center_lat={center_lat:.3f}, surface={surface}')
                continue
            loc_pack = (tcsh_loc, part_loc, brdf_loc, scat_loc, prop_loc, out_loc, dsr_loc)
            for ipflag in ipflag_list:
                if ipflag == '3':
                    core_num = 1
                elif ipflag == '0':
                    core_num = 1
                for sza in sza_list:
                    if os.path.exists(dsr_loc + f'/dsr_ipflag{ipflag}_sza{sza}.nc') == True:
                        print(f'exists: case={cases_name}, center_lat={center_lat:.3f}, surface={surface}, ipflag={ipflag}, sza={sza}')
                        continue
                    task_pack = (waveband, saa, ipflag, sza, core_num, save_loc, shdom_loc)
                    rte_config_list.append([task_pack, loc_pack])
            prop_config_list.append([task_pack, loc_pack])
            get_part(cases_dic, cloud_loc, era5_loc, part_loc)
            if surface == 'land':
                get_brdf_land(cases_dic, rossli_loc, cloud_loc, era5_loc, waveband[2], 1000, brdf_loc, 0)
            elif surface == 'sea':
                get_brdf_sea(cases_dic, cloud_loc, era5_loc, waveband[2], 1000, brdf_loc)
    run_prop(prop_config_list, 10)
    run_rte(rte_config_list, 90)