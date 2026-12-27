"""
Download MODIS MCD43A1 surface parameters for the continental case.

The Ross-Li land surface model uses the tiles that cover the reconstructed
cloud domain on the MODIS acquisition date. This script derives their tile
indices from domain.nc and retrieves the matching files via earthaccess.

Reconstruct Case2 or use the supplied domain before running this script.
Check the Example_Cases path and sign in to NASA Earthdata when prompted.
The downloaded tiles are stored under Example_Cases/RossLi.
"""
import os
import re
import glob
import numpy as np
import xarray as xr
import datetime
import earthaccess

abspath = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

def _parse_modis_date_from_cases_date(cases_date):
    """Extract the MODIS acquisition date from a case identifier."""
    parts = cases_date.split('_')
    if 'modis' not in parts:
        raise ValueError(f'Cannot parse MODIS date from cases_date: {cases_date}')
    modis_idx = parts.index('modis')
    modis_date_str = parts[modis_idx + 1]
    yyyy, mm, dd = modis_date_str.split('.')[:3]
    return datetime.date(int(yyyy), int(mm), int(dd))

def _lon_to_180(lon):
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0

def _get_domain_bboxes(lat, lon):
    """
    Return geographic bounds in (west, south, east, north) order.

    Use two bounding boxes when the domain crosses the antimeridian.
    """
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    valid = np.isfinite(lat) & np.isfinite(lon)
    if not np.any(valid):
        raise ValueError('No valid lat/lon in domain.')
    lat_valid = lat[valid]
    lon_valid = lon[valid]
    south = float(np.nanmin(lat_valid))
    north = float(np.nanmax(lat_valid))
    lon_span_direct = float(np.nanmax(lon_valid) - np.nanmin(lon_valid))
    if lon_span_direct <= 180.0:
        west = float(np.nanmin(lon_valid))
        east = float(np.nanmax(lon_valid))
        return [(west, south, east, north)]
    else:
        bboxes = []
        lon_pos = lon_valid[lon_valid >= 0]
        lon_neg = lon_valid[lon_valid < 0]
        if lon_pos.size > 0:
            bboxes.append((float(np.nanmin(lon_pos)), south, 180.0, north))
        if lon_neg.size > 0:
            bboxes.append((-180.0, south, float(np.nanmax(lon_neg)), north))
        if len(bboxes) == 0:
            raise ValueError('Failed to build dateline-crossing bboxes.')
        return bboxes

def _modis_tile_from_latlon(lat, lon):
    """
    Map latitude and longitude arrays to MODIS sinusoidal tile indices h and v.

    Accept either longitude convention and preserve the input shape.
    """
    lat = np.asarray(lat, dtype = np.float64)
    lon = _lon_to_180(lon)
    R = 6371007.181
    tile_size = 1111950.519667
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    x = R * lon_rad * np.cos(lat_rad)
    y = R * lat_rad
    h = np.floor((x + 20015109.354) / tile_size).astype(int)
    v = np.floor((10007554.677 - y) / tile_size).astype(int)
    return h, v

def _get_needed_modis_tiles(lat, lon):
    """List the MODIS tiles containing grid points in the reconstructed domain."""
    lat = np.asarray(lat, dtype = np.float64)
    lon = np.asarray(lon, dtype = np.float64)
    valid = (np.isfinite(lat) & np.isfinite(lon) & (lat >= -90.0) & (lat <= 90.0))
    if not np.any(valid):
        raise ValueError('No valid lat/lon for MODIS tile calculation.')
    h, v = _modis_tile_from_latlon(lat[valid], lon[valid])
    valid_tile = ((h >= 0) & (h <= 35) & (v >= 0) & (v <= 17))
    h = h[valid_tile]
    v = v[valid_tile]
    if h.size == 0:
        raise ValueError('No valid MODIS tile found from domain lat/lon.')
    tiles = sorted(set([f'h{hh:02d}v{vv:02d}' for hh, vv in zip(h, v)]))
    return tiles

def _get_result_filename(result):
    """Extract the HDF filename from an earthaccess search result."""
    try:
        links = result.data_links()
        for link in links:
            filename = os.path.basename(link.split('?')[0])
            if filename.endswith('.hdf'):
                return filename
    except Exception:
        pass
    text = str(result)
    m = re.search(r'MCD43A1\.A\d{7}\.h\d{2}v\d{2}\.\d{3}\.\d+\.hdf', text)
    if m is not None:
        return m.group(0)
    return text

def download_mcd43a1(domain_nc_path, cases_date, brdf_path, version = '061'):
    """
    Find and download MCD43A1 tiles for the domain and observation date.

    Reuse a complete local set. Otherwise, search by date and
    geographic bounds, then match the date tag and tile
    indices in the filenames before downloading.
    """
    modis_date = _parse_modis_date_from_cases_date(cases_date)
    yyyyddd = modis_date.strftime('%Y%j')
    start_date = modis_date.strftime('%Y-%m-%d')
    end_date = (modis_date + datetime.timedelta(days = 1)).strftime('%Y-%m-%d')
    with xr.open_dataset(domain_nc_path) as ds:
        lat = np.asarray(ds['lat'].values, dtype = np.float64)
        lon = np.asarray(ds['lon'].values, dtype = np.float64)
    bboxes = _get_domain_bboxes(lat, lon)
    needed_tiles = _get_needed_modis_tiles(lat, lon)
    os.makedirs(brdf_path, exist_ok = True)
    print(f'MCD43A1 target: A{yyyyddd}, needed_tiles={needed_tiles}, bboxes={bboxes}')
    # Reuse the local files if all required tiles are available.
    local_files_by_tile = {}
    for tile in needed_tiles:
        files_this_tile = sorted(glob.glob(os.path.join(brdf_path, f'MCD43A1.A{yyyyddd}.{tile}.{version}.*.hdf')))
        if len(files_this_tile) > 0:
            local_files_by_tile[tile] = files_this_tile[-1]
    if set(local_files_by_tile.keys()) == set(needed_tiles):
        local_files = [local_files_by_tile[tile] for tile in needed_tiles]
        print(f'Use existing local MCD43A1 files: {len(local_files)}')
        for p in local_files:
            print('  ', os.path.basename(p))
        return local_files
    all_results = []
    for bbox in bboxes:
        results = earthaccess.search_data(short_name = 'MCD43A1', version = version, temporal = (start_date, end_date), bounding_box = bbox, count = 500)
        print(f'CMR broad search bbox={bbox}, results={len(results)}')
        all_results.extend(results)
    if len(all_results) == 0:
        raise FileNotFoundError(f'No MCD43A1 broad-search results for {cases_date}, date={start_date}, bboxes={bboxes}')
    # Filter the search results by acquisition date, tile, and product version.
    wanted_names = []
    for tile in needed_tiles:
        wanted_names.append(re.compile(rf'^MCD43A1\.A{yyyyddd}\.{tile}\.{version}\.\d+\.hdf$'))
    selected_results = []
    seen = set()
    for r in all_results:
        filename = _get_result_filename(r)
        matched = any(pat.match(filename) for pat in wanted_names)
        if matched and filename not in seen:
            selected_results.append(r)
            seen.add(filename)
    print(f'Filtered MCD43A1 results: {len(selected_results)}')
    for r in selected_results:
        print('  ', _get_result_filename(r))
    selected_filenames = [_get_result_filename(r) for r in selected_results]
    found_tiles = set()
    for filename in selected_filenames:
        m = re.search(r'h\d{2}v\d{2}', filename)
        if m is not None:
            found_tiles.add(m.group(0))
    missing_tiles = set(needed_tiles) - found_tiles
    if len(missing_tiles) > 0:
        all_names = [_get_result_filename(r) for r in all_results]
        print('Available MCD43A1 files from broad search:')
        for name in sorted(set(all_names)):
            print('  ', name)
        raise FileNotFoundError(f'Missing MCD43A1 tiles for A{yyyyddd}: missing={sorted(missing_tiles)}, needed={needed_tiles}, found={sorted(found_tiles)}')
    if len(selected_results) == 0:
        all_names = [_get_result_filename(r) for r in all_results]
        print('Available MCD43A1 files from broad search:')
        for name in sorted(set(all_names)):
            print('  ', name)
        raise FileNotFoundError(f'No exact MCD43A1 file found for A{yyyyddd}, tiles={needed_tiles}. Broad search returned {len(all_results)} results.')
    downloaded_files = earthaccess.download(selected_results,local_path = brdf_path)
    downloaded_files = [str(p) for p in downloaded_files]
    print(f'Downloaded MCD43A1 for {cases_date}: A{yyyyddd}, files={len(downloaded_files)}, out_dir={brdf_path}')
    for p in downloaded_files:
        print('  ', os.path.basename(p))
    return downloaded_files

if __name__ == '__main__':
    # Reuse saved Earthdata credentials when available.
    earthaccess.login(strategy = 'interactive', persist = True)

    save_loc = abspath + '/Example_Cases'

    # Only the continental case requires MCD43A1 land surface parameters.
    cases_dic_list = [{'name':'Case2', 'date':'cloudsat_2010.06.01.03.27_modis_2010.06.01.04.25_lat_40_lon_134_1', 'center_lat_list':[44]}]

    for cases_dic in cases_dic_list:
        center_lat_list = cases_dic['center_lat_list']
        for center_lat in center_lat_list:
            cases_name = cases_dic['name']
            cloud_path = save_loc + f'/Concat/{cases_name}/Lat_{float(center_lat):.2f}/domain.nc'
            brdf_path = save_loc + f'/RossLi/{cases_name}/Lat_{float(center_lat):.2f}'
            print(cases_name)
            brdf_files = download_mcd43a1(domain_nc_path = cloud_path, cases_date = cases_dic['date'], brdf_path = brdf_path)