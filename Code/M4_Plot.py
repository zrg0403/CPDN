"""
Plot the two representative cases shown in Figures 3–6 and S8.

Read the supplied MODIS swaths, matched CloudSat profiles, CPDN ensemble
and gridded cloud fields, and SHDOM surface fluxes from Example_Cases.
The figures show the cloud structure, ensemble spread, and differences
between the 1D and 3D surface irradiance fields.

Save the figures as PNG files under Example_Cases/Plot.
"""
import os
import glob
import math
import cmaps
import datetime
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tqdm import tqdm
from pyhdf.SD import SD, SDC
from matplotlib.colors import LogNorm, SymLogNorm
from scipy.interpolate import griddata, interp1d
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

plt.rcParams.update({'font.family':'Times New Roman', 'font.size':25, 'axes.titlesize':25, 'axes.labelsize':25, 'xtick.labelsize':25, 'ytick.labelsize':25, 'legend.fontsize':25, 'figure.titlesize':25})

def scale_modis(rgb):
    """Apply a piecewise linear contrast stretch to the MODIS true-color image."""
    rgb = np.asarray(rgb, dtype = float)
    rgb = np.clip(rgb, 0, 1)
    x = np.array([0, 30, 60, 120, 190, 255]) / 255
    y = np.array([0, 110, 160, 210, 240, 255]) / 255
    f = interp1d(x, y, bounds_error = False, fill_value = (0, 1))
    rgb_out = f(rgb)
    return np.clip(rgb_out, 0, 1)

def plot_conclusion(save_loc, cases_dic = None, center_lat = None):
    def _mass_ok(lwc, iwc):
        return np.isfinite(lwc) & np.isfinite(iwc) & (lwc >= 0) & (iwc >= 0)
    def _cwc(lwc, iwc, mass_threshold = 1.0):
        """
        Sum the contributions from each phase above the threshold in mg m^-3.

        Valid clear-sky bins contribute zero.
        Missing or negative inputs return NaN.
        """
        return np.where(_mass_ok(lwc, iwc), np.where(lwc > mass_threshold, lwc, 0.0) + np.where(iwc > mass_threshold, iwc, 0.0), np.nan)
    def plot_cases():
        """Plot MODIS true color, along-track profiles, and the 3D CWC field."""
        def _to_local_km(lat, lon, lat0, lon0, radius_km = 6371.0088):
            lat = np.asarray(lat, dtype = np.float64)
            lon = np.asarray(lon, dtype = np.float64)
            lat0 = float(lat0)
            lon0 = float(lon0)
            dlon = ((lon - lon0 + 180.0) % 360.0) - 180.0
            lat_rad = np.deg2rad(lat)
            lat0_rad = np.deg2rad(lat0)
            dlat_rad = lat_rad - lat0_rad
            dlon_rad = np.deg2rad(dlon)
            mean_lat_rad = np.deg2rad((lat + lat0) / 2.0)
            east_km = radius_km * dlon_rad * np.cos(mean_lat_rad)
            north_km = radius_km * dlat_rad
            if east_km.ndim == 0:
                return np.array([float(east_km), float(north_km)], dtype = np.float64)
            return np.stack([east_km, north_km], axis = 0)
        def _center_to_edge_2d(a):
            """Estimate pixel corners from a 2D array of pixel centers."""
            a = np.asarray(a, dtype = float)
            ny, nx = a.shape
            ap = np.empty((ny + 2, nx + 2), dtype = float)
            ap[1:-1, 1:-1] = a
            # Extrapolate one cell beyond each edge before averaging neighboring centers.
            ap[0, 1:-1] = 2 * a[0, :] - a[1, :]
            ap[-1, 1:-1] = 2 * a[-1, :] - a[-2, :]
            ap[1:-1, 0] = 2 * a[:, 0] - a[:, 1]
            ap[1:-1, -1] = 2 * a[:, -1] - a[:, -2]
            ap[0, 0] = 2 * ap[0, 1] - ap[0, 2]
            ap[0, -1] = 2 * ap[0, -2] - ap[0, -3]
            ap[-1, 0] = 2 * ap[-1, 1] - ap[-1, 2]
            ap[-1, -1] = 2 * ap[-1, -2] - ap[-1, -3]
            edge = 0.25 * (ap[:-1, :-1] + ap[1:, :-1] + ap[:-1, 1:] + ap[1:, 1:])
            return edge
        def _convert_lon_to_extent(lon, extent):
            lon = np.asarray(lon, dtype = float).copy()
            if extent[0] < 0 and np.nanmedian(lon) > 180:
                lon = lon - 360
            elif extent[0] >= 0 and np.nanmedian(lon) < 0:
                lon = lon % 360
            return lon
        def _align_rgb_lonlat(rgb, lon, lat):
            """Align the RGB array with the MODIS geolocation grid."""
            rgb = np.asarray(rgb, dtype = float)
            lon = np.asarray(lon, dtype = float)
            lat = np.asarray(lat, dtype = float)
            lon = np.squeeze(lon)
            lat = np.squeeze(lat)
            if lon.shape != lat.shape:
                raise ValueError(f'MODIS geolocation shapes differ: {lon.shape}, {lat.shape}')
            if rgb.shape[:2] == lon.shape:
                return rgb, lon, lat
            if rgb.transpose(1, 0, 2).shape[:2] == lon.shape:
                return rgb.transpose(1, 0, 2), lon, lat
            if rgb.shape[:2] == lon.T.shape:
                return rgb, lon.T, lat.T
            if rgb.transpose(1, 0, 2).shape[:2] == lon.T.shape:
                return rgb.transpose(1, 0, 2), lon.T, lat.T
            raise ValueError(f'Cannot align RGB {rgb.shape} with MODIS geolocation {lon.shape}.')
        def _plot_geolocated_rgb(ax, rgb, modis_lon, modis_lat, extent):
            """Draw the swath using the geolocation of each MODIS pixel."""
            rgb_plot, lon_plot, lat_plot = _align_rgb_lonlat(rgb, modis_lon, modis_lat)
            rgb_plot = np.asarray(rgb_plot, dtype = float)
            rgb_plot = np.clip(rgb_plot, 0, 1)
            lon_plot = _convert_lon_to_extent(lon_plot, extent)
            lon_edge = _center_to_edge_2d(lon_plot)
            lat_edge = _center_to_edge_2d(lat_plot)
            ny, nx = rgb_plot.shape[:2]
            rgba = np.ones((ny, nx, 4), dtype = float)
            rgba[..., :3] = rgb_plot
            rgba[..., 3] = 1.0
            dummy = np.zeros((ny, nx), dtype = float)
            mesh = ax.pcolormesh(lon_edge, lat_edge, dummy, shading = 'flat', transform = ccrs.PlateCarree(), linewidth = 0, antialiased = False, zorder = 1)
            mesh._A = None
            mesh.set_facecolors(rgba.reshape(-1, 4))
            return mesh
        def _get_domain_outline_from_cloud_lonlat(cloud_lon, cloud_lat, extent = None):
            """Trace the outermost grid cells of the reconstructed domain."""
            lon = np.asarray(cloud_lon, dtype = float)
            lat = np.asarray(cloud_lat, dtype = float)
            lon = np.squeeze(lon)
            lat = np.squeeze(lat)
            if extent is not None:
                lon = _convert_lon_to_extent(lon, extent)
            if lon.ndim == 2 and lat.ndim == 2:
                if lon.shape != lat.shape:
                    raise ValueError(f'Invalid domain geolocation shapes: {lon.shape}, {lat.shape}')
                outline_lon = np.concatenate([lon[0, :], lon[1:, -1], lon[-1, -2::-1], lon[-2:0:-1, 0], np.array([lon[0, 0]])])
                outline_lat = np.concatenate([lat[0, :], lat[1:, -1], lat[-1, -2::-1], lat[-2:0:-1, 0], np.array([lat[0, 0]])])
            valid = np.isfinite(outline_lon) & np.isfinite(outline_lat)
            return outline_lon[valid], outline_lat[valid]
        def _plot_rgb(var, extent, xticks, yticks, order):
            plt.figure(figsize = (8, 8))
            ax = plt.subplot(1, 1, 1, projection = ccrs.PlateCarree())
            ax.set_extent(extent, crs = ccrs.PlateCarree())
            ax.set_xticks(xticks, crs = ccrs.PlateCarree())
            ax.set_yticks(yticks, crs = ccrs.PlateCarree())
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 8, top = False, right = False)
            _plot_geolocated_rgb(ax = ax, rgb = var, modis_lon = modis_lon, modis_lat = modis_lat, extent = extent)
            cloudsat_lon_plot = _convert_lon_to_extent(cloudsat_lon, extent)
            ax.scatter(cloudsat_lon_plot, cloudsat_lat, color = 'darkred', marker = 'o', s = 15, transform = ccrs.PlateCarree(), zorder = 9)
            outline_lon, outline_lat = _get_domain_outline_from_cloud_lonlat(cloud_lon = cloud_lon, cloud_lat = cloud_lat, extent = extent)
            plt.scatter(outline_lon, outline_lat, s = 15, color = 'orange', transform = ccrs.PlateCarree(), zorder = 10)
            plt.title(f'True Color, {modis_year}.{modis_month}.{modis_day} {modis_hour:0>2}:{modis_minute:0>2} UTC', loc = 'center')
            plt.title(order, loc = 'left', weight = 'bold')
            plt.savefig(plot_loc + f'/{order}_TrueColor.png', dpi = 300, bbox_inches = None)
            plt.close()
        def _plot_rgb_domain(rgb, modis, cloud_3d, cloudsat_lat, cloudsat_lon, center_lat, order, tick_step_km):
            """
            Resample MODIS true color to the 3D
            domain and overlay the CloudSat track.
            """
            def _match_lon_range(src_lon, ref_lon):
                src_lon = np.asarray(src_lon, dtype = np.float64).copy()
                ref_lon = np.asarray(ref_lon, dtype = np.float64)
                src_med = np.nanmedian(src_lon)
                ref_med = np.nanmedian(ref_lon)
                if (src_med > 180) and (ref_med < 0):
                    src_lon[src_lon > 180] -= 360
                elif (src_med < 0) and (ref_med > 180):
                    src_lon[src_lon < 0] += 360
                return src_lon
            def _prepare_target_lonlat(cloud_3d):
                target_lon = np.asarray(cloud_3d['lon'].values, dtype = np.float64)
                target_lat = np.asarray(cloud_3d['lat'].values, dtype = np.float64)
                x_km = np.asarray(cloud_3d['x_km'].values, dtype = np.float64)
                y_km = np.asarray(cloud_3d['y_km'].values, dtype = np.float64)
                target_lon = np.squeeze(target_lon)
                target_lat = np.squeeze(target_lat)
                if target_lon.shape != target_lat.shape:
                    raise ValueError(f'Target longitude and latitude arrays have different shapes ({target_lon.shape} vs. {target_lat.shape}).')
                expect_shape = (len(x_km), len(y_km))
                if target_lon.shape == expect_shape:
                    return target_lon, target_lat, x_km, y_km
                elif target_lon.T.shape == expect_shape:
                    return target_lon.T, target_lat.T, x_km, y_km
                else:
                    raise ValueError(f'Expected a target grid of shape {expect_shape} from x_km and y_km, got {target_lon.shape}.')
            def _interp_rgb_to_domain(rgb_src, lon_src, lat_src, target_lon, target_lat):
                rgb_domain = np.full(target_lon.shape + (3,), np.nan, dtype = np.float32)
                pts = np.column_stack([lon_src.ravel(), lat_src.ravel()])
                for c in range(3):
                    val = rgb_src[:, :, c].ravel()
                    valid = (np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(val))
                    if np.count_nonzero(valid) < 4:
                        continue
                    channel = griddata(pts[valid], val[valid], (target_lon, target_lat), method = 'nearest')
                    rgb_domain[:, :, c] = channel.astype(np.float32)
                return rgb_domain
            def _cloudsat_track_to_domain_km(cloudsat_lat, cloudsat_lon, center_lat):
                cloudsat_lat = np.asarray(cloudsat_lat, dtype = np.float64)
                cloudsat_lon = np.asarray(cloudsat_lon, dtype = np.float64)
                lat_max = center_lat + 1.0
                lat_min = center_lat - 1.0
                valid_idx = np.where((cloudsat_lat >= lat_min) & (cloudsat_lat <= lat_max))[0]
                if len(valid_idx) < 3:
                    return None, None
                track_lat = cloudsat_lat[valid_idx]
                idx_center = valid_idx[np.argmin(np.abs(track_lat - center_lat))]
                idx_south = valid_idx[np.argmin(np.abs(track_lat - (center_lat - 1.0)))]
                idx_north = valid_idx[np.argmin(np.abs(track_lat - (center_lat + 1.0)))]
                center_lat0 = float(cloudsat_lat[idx_center])
                center_lon0 = float(cloudsat_lon[idx_center])
                p_south = _to_local_km(cloudsat_lat[idx_south], cloudsat_lon[idx_south], center_lat0, center_lon0)
                p_north = _to_local_km(cloudsat_lat[idx_north], cloudsat_lon[idx_north], center_lat0, center_lon0)
                t = p_north - p_south
                t_norm = np.hypot(t[0], t[1])
                if t_norm < 1e-6:
                    t = np.array([0.0, 1.0], dtype = np.float64)
                    t_norm = 1.0
                t = t / t_norm
                n = np.array([t[1], -t[0]], dtype = np.float64)
                x_track = []
                y_track = []
                for clat, clon in zip(cloudsat_lat, cloudsat_lon):
                    p = _to_local_km(clat, clon, center_lat0, center_lon0)
                    x_local = p[0] * n[0] + p[1] * n[1]
                    y_local = p[0] * t[0] + p[1] * t[1]
                    x_track.append(x_local)
                    y_track.append(y_local)
                return np.asarray(x_track), np.asarray(y_track)
            target_lon, target_lat, x_km, y_km = _prepare_target_lonlat(cloud_3d)
            src_lon = np.asarray(modis['modis_lon'].values, dtype = np.float64)
            src_lat = np.asarray(modis['modis_lat'].values, dtype = np.float64)
            src_rgb, src_lon, src_lat = _align_rgb_lonlat(rgb, src_lon, src_lat)
            src_lon = _match_lon_range(src_lon, target_lon)
            rgb_domain = _interp_rgb_to_domain(rgb_src = src_rgb, lon_src = src_lon, lat_src = src_lat, target_lon = target_lon, target_lat = target_lat)
            rgb_domain[np.any(~np.isfinite(rgb_domain), axis = -1)] = 1.0
            rgb_domain = np.clip(rgb_domain, 0.0, 1.0)
            extent = [-100, 100, -100, 100]
            xticks = np.arange(-100, 100.1, tick_step_km)
            yticks = np.arange(-100, 100.1, tick_step_km)
            xtick_labels = np.arange(0, 200.1, tick_step_km).astype(int)
            ytick_labels = np.arange(0, 200.1, tick_step_km).astype(int)
            plt.figure(figsize = (6, 6))
            ax = plt.subplot(1, 1, 1)
            ax.imshow(rgb_domain.transpose(1, 0, 2)[:, ::-1], origin = 'lower', extent = extent, interpolation = 'nearest', aspect = 'equal')
            if (cloudsat_lat is not None) and (cloudsat_lon is not None) and (center_lat is not None):
                x_track, y_track = _cloudsat_track_to_domain_km(cloudsat_lat, cloudsat_lon, center_lat)
                if x_track is not None:
                    inside = ((x_track >= extent[0]) & (x_track <= extent[1]) & (y_track >= extent[2]) & (y_track <= extent[3]))
                    ax.scatter(x_track[inside], y_track[inside], color = 'darkred', marker = 'o', s = 15, zorder = 10)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xlabel('X (km)')
            ax.set_ylabel('Y (km)')
            ax.set_xticks(xticks, xtick_labels)
            ax.set_yticks(yticks, ytick_labels)
            ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 8, top = False, right = False)
            plt.tight_layout()
            plt.savefig(plot_loc + f'/{order}_TrueColor_Domain.png', dpi = 300, bbox_inches = None)
            plt.close()
        def _plot_profile(var, title, order):
            plt.figure(figsize = (10, 5))
            ax = plt.subplot(1, 1, 1)
            ax.xaxis.set_major_formatter(LatitudeFormatter())
            contourf = plt.pcolor(cloudsat_lat, np.arange(0, 19.2 - 0.001, 0.24), np.ma.log(var), cmap = cmaps.WhiteBlueGreenYellowRed, vmin = np.log(1), vmax = np.log(1000))
            colorbar = plt.colorbar(contourf, shrink = 0.4, orientation = 'horizontal', pad = 0.2, extend = 'both')
            orig_ticks = [1, 10, 100, 1000]
            log_ticks = np.log(orig_ticks)
            colorbar.set_ticks(log_ticks)
            colorbar.set_ticklabels([r'10$^{\mathregular{0}}$', r'10$^{\mathregular{1}}$', r'10$^{\mathregular{2}}$', r'10$^{\mathregular{3}}$'])
            minor_orig = []
            for exp in range(0, 4):
                for coef in range(2, 10):
                    val = coef * (10 ** exp)
                    if 1 <= val <= 1000:
                        if val not in [1, 10, 100, 1000]:
                            minor_orig.append(val)
            minor_orig = sorted(minor_orig)
            minor_log = np.log(minor_orig)
            colorbar.ax.xaxis.set_ticks(minor_log, minor = True)
            colorbar.ax.tick_params(axis = 'x', which = 'minor', length = 3)
            colorbar.set_label(label = r'Cloud Water Content (mg/m$^{\mathregular{3}}$)')
            plt.ylim(0, 18)
            ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 8, top = False, right = False)
            plt.xticks(np.arange(math.ceil(np.min(cloudsat_lat)), math.floor(np.max(cloudsat_lat)) + 0.1, 4))
            plt.yticks(np.arange(0, 18.1, 6))
            plt.ylabel('Height (km)')
            plt.title(title, loc = 'center')
            plt.title(order, loc = 'left', weight = 'bold')
            plt.tight_layout()
            plt.savefig(plot_loc + f'/{order}_{title}.png', dpi = 300, bbox_inches = None)
            plt.close()
        def _plot_3d(order):
            height = 15
            level_list = np.arange(int(height / 0.24) + 1)
            fig = plt.figure(figsize = (20, 20))
            ax = fig.add_subplot(projection = '3d')
            ax.xaxis._axinfo['grid'].update({'linestyle':'--', 'linewidth':0.5, 'color':'grey', 'alpha':0.3})
            ax.yaxis._axinfo['grid'].update({'linestyle':'--', 'linewidth':0.5, 'color':'grey', 'alpha':0.3})
            ax.zaxis._axinfo['grid'].update({'linestyle':'--', 'linewidth':0.5, 'color':'grey', 'alpha':0.3})
            plt.gca().set_box_aspect((4, 4, 2))
            ax.view_init(elev = 40, azim = 70)
            for level in tqdm(level_list):
                data = np.array(cwc_3d[:, :, level])
                # The 10 mg m^-3 CWC threshold applies only to this 3D visualization.
                data[np.where(data <= 10)] = np.nan
                contourf = ax.contourf(np.arange(200), np.arange(200), np.log(data), zdir = 'z', offset = level, levels = np.linspace(np.log(10), np.log(1000), 41), cmap = cmaps.WhiteBlueGreenYellowRed, extend = 'both', alpha = 0.65)
            ax.set_xticks(np.arange(0, 200 + 0.1, 50))
            ax.set_yticks(np.arange(0, 200 + 0.1, 50))
            ax.set_zticks(np.linspace(0, height, 4) / 0.24, np.linspace(0, height, 4).astype(int))
            ax.set_xlim(0 - 2, 200)
            ax.set_ylim(0 - 2, 200)
            ax.set_zlim(0, height / 0.24)
            ax.zaxis.set_rotate_label(False)
            plt.gca().invert_xaxis()
            plt.gca().invert_yaxis()
            ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 5, top = False, right = False)
            ax.tick_params(axis = 'z', which = 'major', direction = 'out', length = 5, width = 1, pad = 7, top = False, right = False)
            colorbar = fig.colorbar(contourf, shrink = 0.4, pad = 0.07, extend = 'both')
            orig_ticks = [10, 100, 1000]
            log_ticks = np.log(orig_ticks)
            colorbar.set_ticks(log_ticks)
            colorbar.set_ticklabels([r'10$^{\mathregular{1}}$', r'10$^{\mathregular{2}}$', r'10$^{\mathregular{3}}$'])
            minor_orig = []
            for exp in range(1, 4):
                for coef in range(2, 10):
                    val = coef * (10 ** exp)
                    if 10 <= val <= 1000:
                        if val not in [10, 100, 1000]:
                            minor_orig.append(val)
            minor_orig = sorted(minor_orig)
            minor_log = np.log(minor_orig)
            colorbar.ax.yaxis.set_ticks(minor_log, minor = True)
            colorbar.ax.tick_params(axis = 'y', which = 'minor', length = 3)
            colorbar.set_label(label = r'Cloud Water Content (mg/m$^{\mathregular{3}}$)')
            ax.set_xlabel('X (km)', labelpad = 20)
            ax.set_ylabel('Y (km)', labelpad = 20)
            ax.set_zlabel('Height (km)', rotation = 90, labelpad = 12)
            plt.title(order, loc = 'left', weight = 'bold', x = 0.05, y = 0.8)
            plt.savefig(plot_loc + f'/{order}_3D.png', dpi = 300, bbox_inches = None)
            plt.close()
        cases_name = cases_dic['name']
        cases_date = cases_dic['date']
        modis_date = cases_date.split('_')[3]
        modis_year = modis_date.split('.')[0]
        modis_month = modis_date.split('.')[1]
        modis_day = modis_date.split('.')[2]
        modis_hour = modis_date.split('.')[3]
        modis_minute = modis_date.split('.')[4]
        modis_doy = f"{datetime.date(int(modis_year), int(modis_month), int(modis_day)).strftime('%j')}"
        plot_loc = save_loc + f'/Plot/Cases/{cases_name}/Lat_{center_lat:.2f}'
        if not os.path.exists(plot_loc):
            os.makedirs(plot_loc)
        cloud_3d = xr.open_dataset(save_loc + f'/Concat/{cases_name}/Lat_{center_lat:.2f}/domain.nc')
        lwc_3d = cloud_3d['lwc']
        iwc_3d = cloud_3d['iwc']
        cwc_3d = _cwc(np.array(lwc_3d), np.array(iwc_3d))[::-1].transpose(1, 0, 2)
        cloud_lat = np.array(cloud_3d['lat'])
        cloud_lon = np.array(cloud_3d['lon'])
        modis = xr.open_dataset(save_loc + f'/DataSet/{cases_name}/modis_{modis_date}.nc')
        modis_lon = np.array(modis['modis_lon'])
        modis_lat = np.array(modis['modis_lat'])
        y = xr.open_dataset(save_loc + f'/DataSet/{cases_name}/{cases_date}.nc')
        y_cwc = _cwc(np.array(y['lwc'])[:, 20:100], np.array(y['iwc'])[:, 20:100]).T
        output = xr.open_dataset(save_loc + f'/Profile_Ensemble/{cases_name}/output_{cases_date}.nc')
        output_cwc = _cwc(np.array(output['lwc']), np.array(output['iwc'])).T
        output_sample = xr.open_dataset(save_loc + f'/Profile_Ensemble/{cases_name}/output_sample_{cases_date}.nc')
        output_cwc_sample = _cwc(np.array(output_sample['lwc']), np.array(output_sample['iwc'])).T
        cloudsat_lon = np.array(output['cloudsat_lon'])
        cloudsat_lat = np.array(output['cloudsat_lat'])
        radiance = np.array(modis['radiance'])
        lon_max = np.max(modis_lon)
        lon_min = np.min(modis_lon)
        lat_max = np.max(modis_lat)
        lat_min = np.min(modis_lat)
        modis_origin = sorted(glob.glob(save_loc + f'/DataSet/{cases_name}/MYD021KM.A{modis_year}{modis_doy}.{modis_hour}{modis_minute}.*.hdf'))
        modis_origin = SD(modis_origin[0], SDC.READ)
        radiance_scales_list = []
        radiance_offsets_list = []
        reflectance_scales_list = []
        reflectance_offsets_list = []
        radiance_scales_list.append(np.array(modis_origin.select('EV_250_Aggr1km_RefSB').attributes()['radiance_scales'])[0])
        radiance_scales_list.extend(list(np.array(modis_origin.select('EV_500_Aggr1km_RefSB').attributes()['radiance_scales'])[:2]))
        radiance_offsets_list.append(np.array(modis_origin.select('EV_250_Aggr1km_RefSB').attributes()['radiance_offsets'])[0])
        radiance_offsets_list.extend(list(np.array(modis_origin.select('EV_500_Aggr1km_RefSB').attributes()['radiance_offsets'])[:2]))
        reflectance_scales_list.append(np.array(modis_origin.select('EV_250_Aggr1km_RefSB').attributes()['reflectance_scales'])[0])
        reflectance_scales_list.extend(list(np.array(modis_origin.select('EV_500_Aggr1km_RefSB').attributes()['reflectance_scales'])[:2]))
        reflectance_offsets_list.append(np.array(modis_origin.select('EV_250_Aggr1km_RefSB').attributes()['reflectance_offsets'])[0])
        reflectance_offsets_list.extend(list(np.array(modis_origin.select('EV_500_Aggr1km_RefSB').attributes()['reflectance_offsets'])[:2]))
        modis_origin.end()
        ref1 = (((radiance[0].T / radiance_scales_list[0]) + radiance_offsets_list[0]) - reflectance_offsets_list[0]) * reflectance_scales_list[0]
        ref3 = (((radiance[2].T / radiance_scales_list[1]) + radiance_offsets_list[1]) - reflectance_offsets_list[1]) * reflectance_scales_list[1]
        ref4 = (((radiance[3].T / radiance_scales_list[2]) + radiance_offsets_list[2]) - reflectance_offsets_list[2]) * reflectance_scales_list[2]
        rgb = np.dstack((ref1, ref4, ref3))
        rgb[np.any(np.isnan(rgb), axis = -1)] = 1
        rgb = np.clip(rgb, 0, 1)
        if lon_min >= 180:
            extent = [lon_min - 360, lon_max - 360, lat_min, lat_max]
            rgb_xticks = np.arange(math.ceil(lon_min), math.floor(lon_max) + 0.1, 6) - 360
        else:
            extent = [lon_min, lon_max, lat_min, lat_max]
            rgb_xticks = np.arange(math.ceil(lon_min), math.floor(lon_max) + 0.1, 6)
        _plot_rgb(scale_modis(rgb), extent, rgb_xticks, np.arange(math.ceil(lat_min), math.floor(lat_max) + 0.1, 6), '(a)')
        _plot_rgb_domain(rgb = scale_modis(rgb), modis = modis, cloud_3d = cloud_3d, cloudsat_lat = cloudsat_lat, cloudsat_lon = cloudsat_lon, center_lat = center_lat, order = '(a1)', tick_step_km = 50)
        _plot_profile(y_cwc, f'CloudSat', '(b)')
        _plot_profile(output_cwc_sample, f'CPDN, Representative Realization', '(c)')
        _plot_profile(output_cwc, f'CPDN, Ensemble Mean', '(d)')
        _plot_3d('(e)')
    def _rt_pairs(dsr_3d, dsr_1d):
        x, y = np.asarray(dsr_3d, dtype = np.float64), np.asarray(dsr_1d, dtype = np.float64)
        if x.shape != y.shape:
            raise ValueError(f'3D and 1D irradiance arrays have different shapes ({x.shape} vs. {y.shape}).')
        valid = np.isfinite(x) & np.isfinite(y)
        return x[valid], y[valid]
    def _case_sums(x, y):
        # Compute irradiance differences as 1D RT minus 3D RT.
        delta = y - x
        return np.array([x.size, x.sum(), y.sum(), (x*x).sum(), (y*y).sum(), (x*y).sum(), delta.sum(), (delta*delta).sum(), np.abs(delta).sum()], dtype = np.float64)
    def _surface_metrics(sums, sza):
        n, sx, sy, sxx, syy, sxy, sd, sdd, sad = np.moveaxis(np.asarray(sums, dtype = np.float64), -1, 0)
        count = np.where(n > 0, n, np.nan)
        mean_3d, mean_1d = sx / count, sy / count
        vx, vy = sxx - sx * mean_3d, syy - sy * mean_1d
        ok = (n >= 2) & (vx > 1.e-14 * sxx) & (vy > 1.e-14 * syy)
        denom = np.sqrt(np.maximum(vx, 0.) * np.maximum(vy, 0.))
        corr = np.divide(sxy - sx * mean_1d, denom, out = np.full_like(n, np.nan), where = ok)
        rmse, mbe, mae = np.sqrt(sdd / count), sd / count, sad / count
        # Normalize MBE by mean 3D irradiance and RMSE by S0 * cos(SZA).
        nmbe = np.divide(100. * mbe, mean_3d, out = np.full_like(n, np.nan), where = np.abs(mean_3d) > 1.e-12)
        i0 = 1367.0 * np.cos(np.deg2rad(sza))
        return dict(n_pixel = n, mean_3d = mean_3d, mean_1d = mean_1d, corr = np.clip(corr, -1., 1.), rmse = rmse, mbe = mbe, nmbe_pct = nmbe, mae = mae, nrmse_toa_pct = 100. * rmse / i0, nmae_toa_pct = 100. * mae / i0)
    def _metric_row(sums, sza):
        return {k:int(v) if k == 'n_pixel' else float(v) for k, v in _surface_metrics(sums, sza).items()}
    def _read_dsr(path, ipflag, sza):
        with xr.open_dataset(os.path.join(path, f'dsr_ipflag{ipflag}_sza{sza}.nc')) as ds:
            values = np.asarray(ds['dsr'].values, dtype = np.float64).T
        if values.ndim != 2:
            raise ValueError(f'Expected a 2D DSR array, got shape {values.shape}.')
        return values * (1367.0 * np.cos(np.deg2rad(sza)))
    def _plot_scatter_rt(val_x, val_y, sza, title, order, plot_loc):
        # Axis limits affect the display only. Statistics use all valid pairs.
        x, y = _rt_pairs(val_x, val_y)
        if not x.size:
            raise ValueError(f'{title}: No valid 1D and 3D irradiance pairs found.')
        metrics = _metric_row(_case_sums(x, y), sza)
        low, high = 0, {20:2000, 50:1600, 80:400}[sza]
        ticks = np.linspace(low, high, 5)
        outside = np.count_nonzero((x < low) | (x > high) | (y < low) | (y > high))
        if outside:
            print(f'{title}: {outside:,} of {x.size:,} pairs fall outside the plot limits but are included in all metrics.')
        edges = np.linspace(low, high, 81)
        fig, ax = plt.subplots(figsize = (8, 8))
        hist = ax.hist2d(x, y, bins = (edges, edges), norm = LogNorm(vmin = 1, vmax = 1000), cmin = 1, cmap = cmaps.WhiteBlueGreenYellowRed)
        ax.grid(color = 'grey', alpha = 0.3, linestyle = '--')
        ax.plot([low, high], [low, high], c = 'black', linestyle = '--', linewidth = 3)
        ax.set_aspect('equal')
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(r'3D RT (Scaled Irradiance, W/m$^{\mathregular{2}}$)')
        ax.set_ylabel(r'1D RT (Scaled Irradiance, W/m$^{\mathregular{2}}$)')
        ax.set_title(title.replace('SZA=', 'SZA = '), loc = 'center')
        ax.set_title(order, loc = 'left', weight = 'bold')
        labels = []
        for key, label, unit in (('rmse', 'RMSE', ' W/m²'), ('mbe', 'MBE', ' W/m²'), ('nrmse_toa_pct', 'NRMSE', '%'), ('nmbe_pct', 'NMBE', '%'), ('corr', 'R', '')):
            value = metrics[key]
            text = f'{value:.2f}{unit}' if np.isfinite(value) else 'N/A'
            labels.append(f'{label} = {text}'.replace('-', '−'))
        ax.text(0.055, 0.945, '\n'.join(labels), transform = ax.transAxes, ha = 'left', va = 'top', linespacing = 1.0, zorder = 5)
        colorbar = fig.colorbar(hist[3], ax = ax, shrink = 0.8, orientation = 'horizontal', pad = 0.15)
        colorbar.set_label('Sample Count')
        colorbar.set_ticks([1, 10, 100, 1000])
        colorbar.set_ticklabels([rf'10$^{{\mathregular{{{j}}}}}$' for j in range(4)])
        axis = colorbar.ax.xaxis
        axis.set_minor_locator(ticker.LogLocator(base = 10, subs = np.arange(2, 10)))
        axis.set_tick_params(which = 'minor', length = 3)
        filename = plot_loc + f'/{order}_{title}.png'
        fig.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.close(fig)
    def _difference_ticks(sza):
        limit = {20:300, 50:200, 80:100}[sza]
        return np.linspace(-limit, limit, 5)
    def _draw_dsr(fig, ax, var, shift, colorbar_ticks, title, order, difference = False):
        ax.set_aspect(1)
        ax.set_xticks(np.arange(0, 200.1, 50))
        ax.set_yticks(np.arange(0, 200.1, 50))
        ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 8, top = False, right = False)
        cmap = cmaps.BlueRed if difference else cmaps.cmp_b2r
        pcolor = ax.pcolormesh(var, vmin = colorbar_ticks[0], vmax = colorbar_ticks[-1], cmap = cmap, shading = 'flat')
        if shift:
            ax.fill_between([0, shift], 0, 200, color = 'grey', hatch = '//', edgecolor = 'black', linestyle = '-', linewidth = 1, alpha = 1)
        colorbar = fig.colorbar(pcolor, ax = ax, shrink = 0.7, orientation = 'horizontal', pad = 0.15, extend = 'both')
        colorbar.set_ticks(colorbar_ticks)
        if difference:
            colorbar.set_label(label = r'Scaled Irradiance Difference (W/m$^{\mathregular{2}}$)')
        else:
            colorbar.set_label(label = r'Scaled Irradiance (W/m$^{\mathregular{2}}$)')
        ax.set_xlabel('X (km)')
        ax.set_ylabel('Y (km)')
        ax.set_title(title.replace('SZA=', 'SZA = '), loc = 'center')
        ax.set_title(order, loc = 'left', weight = 'bold')
        return colorbar
    def plot_dsr():
        """
        Plot scaled 1D and 3D irradiance maps, differences, and scatter plots
        for each solar zenith angle.
        """
        def _plot_dsr(var, shift, colorbar_ticks, title, order, difference = False):
            fig, ax = plt.subplots(figsize = (8, 8))
            colorbar = _draw_dsr(fig, ax, var, shift, colorbar_ticks, title, order, difference)
            if difference:
                ax.title.set_x(0.57)
            fig.savefig(plot_loc + f'/{order}_{title}.png', dpi = 300, bbox_inches = 'tight', bbox_extra_artists = (colorbar.ax.xaxis.label,))
            plt.close(fig)
        cases_name = cases_dic['name']
        sub = f'{cases_name}/Lat_{center_lat:.2f}'
        plot_loc = save_loc + f'/Plot/DSR/{sub}'
        dsr_loc = save_loc + f'/DSR/{sub}'
        os.makedirs(plot_loc, exist_ok = True)
        sza_list = [20, 50, 80]
        order_list = [['a', 'b', 'c', 'd'], ['e', 'f', 'g', 'h'], ['i', 'j', 'k', 'l']]
        for plot_num, sza in enumerate(sza_list):
            # IPflag 3 selects 1D RT and IPflag 0 selects 3D RT.
            dsr_1d = _read_dsr(dsr_loc, 3, sza)
            dsr_3d = _read_dsr(dsr_loc, 0, sza)
            # For the scatter plots, retain only columns with complete direct-beam paths.
            # The domain top is 18.96 km and the horizontal spacing is 1 km.
            shift = int(np.ceil((0.24 * 79) * np.tan(np.deg2rad(sza))))
            if sza == 20:
                colorbar_ticks_dsr = np.arange(200, 1400.1, 300)
            elif sza == 50:
                colorbar_ticks_dsr = np.arange(100, 900.1, 200)
            elif sza == 80:
                colorbar_ticks_dsr = np.arange(40, 200.1, 40)
            _plot_dsr(dsr_1d, 0, colorbar_ticks_dsr, f'1D RT, SZA={sza}°', f'({order_list[plot_num][0]})')
            _plot_dsr(dsr_3d, shift, colorbar_ticks_dsr, f'3D RT, SZA={sza}°', f'({order_list[plot_num][1]})')
            _plot_dsr(dsr_1d - dsr_3d, shift, _difference_ticks(sza), f'1D RT − 3D RT, SZA={sza}°', f'({order_list[plot_num][2]})', difference = True)
            _plot_scatter_rt(dsr_3d[:, shift:], dsr_1d[:, shift:], sza, f'SZA={sza}°', f'({order_list[plot_num][3]})', plot_loc)
    def _ensemble_fields(profile_loc, date_idx, ref_ds, point_slice):
        def _sd(values):
            enough = np.isfinite(values).sum(axis = 0) >= 2
            sd = np.full(enough.shape, np.nan)
            if enough.any():
                sd[enough] = np.nanstd(values[:, enough], axis = 0, dtype = np.float64, ddof = 0)
            return sd
        ensemble_path = profile_loc + f'/output_ensemble_{date_idx}.nc'
        output_path = profile_loc + f'/output_{date_idx}.nc'
        with xr.open_dataset(ensemble_path) as ens, xr.open_dataset(output_path) as out:
            for ds in (out, ref_ds):
                if ds.sizes['point'] != ens.sizes['point']:
                    raise ValueError(f'{date_idx}: Along-track profile counts differ across files.')
                for key in ('cloudsat_lat', 'cloudsat_lon'):
                    if not np.array_equal(np.asarray(ens[key][point_slice], dtype = np.float32), np.asarray(ds[key][point_slice], dtype = np.float32), equal_nan = True):
                        raise ValueError(f'{date_idx}: Values of {key} differ across files.')
            if ens.sizes['cloudsat_height'] != 80 or out.sizes['cloudsat_height'] != 80 or ref_ds.sizes['cloudsat_height'] < 100:
                raise ValueError(f'{date_idx}: Expected 80 levels in both CPDN files and at least 100 CloudSat levels for the slice [20:100].')
            lat = np.asarray(ens['cloudsat_lat'][point_slice])
            status = np.asarray(ens['member_status'][:, point_slice])
            selected = status == 1
            m, p = np.nonzero(selected)
            k = np.cumsum(selected, axis = 0)[m, p] - 1
            shape = (int(selected.sum(axis = 0).max(initial = 0)), lat.size, 80)
            def _selected(a):
                b = np.full(shape, np.nan, dtype = np.float32)
                b[k, p] = a[m, p]
                return b
            names = ('lwc', 'iwc')
            pred = {v:np.asarray(out[v][point_slice, :], dtype = np.float32) for v in names}
            ref = {v:np.asarray(ref_ds[v][point_slice, 20:100], dtype = np.float32) for v in names}
            lwc = np.asarray(ens['lwc'][:, point_slice, :], dtype = np.float32)
            iwc = np.asarray(ens['iwc'][:, point_slice, :], dtype = np.float32)
            lwc, iwc = _selected(lwc), _selected(iwc)
            cwc = _cwc(lwc, iwc)
            # Compute spread where at least two selected members have valid CWC.
            # Include valid clear-sky values as zeros.
            spread = _sd(cwc)
            obs = _cwc(ref['lwc'], ref['iwc'])
            estimate = _cwc(pred['lwc'], pred['iwc'])
            estimate[~selected.any(axis = 0), :] = 0.0
            error = estimate.astype(np.float64) - obs
            error[(estimate == 0) & (obs == 0)] = np.nan
            spread[~(estimate > 1.0)] = np.nan
            return lat, spread, error
    def plot_cases_ensemble():
        """
        Plot along-track CWC errors and ensemble spread.

        Errors are CPDN minus CloudSat. Show the standard deviation only where
        ensemble-mean CWC exceeds 1 mg m^-3.
        """
        cases_name = cases_dic['name']
        date_idx = cases_dic['date']
        orders = {'Case1':('(a)', '(b)'), 'Case2':('(c)', '(d)')}.get(cases_name, ('(a)', '(b)'))
        case_title = {'Case1':'Oceanic Multilayer Cloud', 'Case2':'Continental Cumulus'}.get(cases_name, cases_name)
        ref_path = save_loc + f'/DataSet/{cases_name}/{date_idx}.nc'
        profile_loc = save_loc + f'/Profile_Ensemble/{cases_name}'
        with xr.open_dataset(ref_path) as ref_ds:
            lat, spread, error = _ensemble_fields(profile_loc, date_idx, ref_ds, slice(None))
        height = np.arange(spread.shape[1]) * 0.24
        plot_loc = save_loc + f'/Plot/Ensemble/{cases_name}'
        os.makedirs(plot_loc, exist_ok = True)
        for values, order, suffix, label, cmap, vmin, ticks, shrink, extend in (
            (error, orders[0], 'CWC_Error', r'CWC Difference (mg/m$^{\mathregular{3}}$)', cmaps.cmp_b2r, -1000.0, [-1000, -100, -10, -1, 0, 1, 10, 100, 1000], 1.0, 'both'),
            (spread, orders[1], 'CWC_Std', r'CWC Ensemble Standard Deviation (mg/m$^{\mathregular{3}}$)', 'Blues', 1.0, [1, 10, 100, 1000], 0.4, 'both'),):
            fig, ax = plt.subplots(figsize = (10, 5))
            ax.xaxis.set_major_formatter(LatitudeFormatter())
            if suffix == 'CWC_Std':
                values = np.ma.masked_less(values, 1.0)
                norm = LogNorm(vmin = 1., vmax = 1000.)
                cmap = plt.get_cmap(cmap).copy()
                cmap.set_under('white')
                cmap.set_bad('white')
            else:
                norm = SymLogNorm(linthresh = 1.0, vmin = vmin, vmax = 1000.0)
            mesh = ax.pcolormesh(lat, height, values.T, shading = 'auto', cmap = cmap, norm = norm)
            bar = fig.colorbar(mesh, ax = ax, orientation = 'horizontal', pad = 0.2, shrink = shrink, aspect = 50 * shrink, ticks = ticks, extend = extend)
            tick_labels = ['0' if t == 0 else ('−' if t < 0 else '') + r'10$^{\mathregular{' + str(int(np.log10(abs(t)))) + '}}$' for t in ticks]
            bar.set_ticklabels(tick_labels)
            if suffix == 'CWC_Std':
                bar.ax.xaxis.set_minor_locator(ticker.LogLocator(base = 10, subs = np.arange(2, 10), numticks = 100))
                bar.ax.xaxis.set_minor_formatter(ticker.NullFormatter())
                bar.ax.tick_params(axis = 'x', which = 'minor', length = 3)
            bar.set_label(label)
            ax.set_ylim(0, 18)
            ax.tick_params(axis = 'both', which = 'major', direction = 'out', length = 5, width = 1, pad = 8, top = False, right = False)
            ax.set_xticks(np.arange(math.ceil(np.min(lat)), math.floor(np.max(lat)) + 0.1, 4))
            ax.set_yticks(np.arange(0, 18.1, 6))
            ax.set_ylabel('Height (km)')
            ax.set_title(case_title, loc = 'center')
            ax.set_title(order, loc = 'left', weight = 'bold')
            fig.tight_layout()
            fig.savefig(plot_loc + f'/{order}_{suffix}.png', dpi = 300, bbox_inches = None)
            plt.close(fig)

    plot_cases()
    plot_cases_ensemble()
    plot_dsr()