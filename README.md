# Cloud Property Diffusion Network (CPDN)

This repository contains the source code for *Retrieval of Cloud Microphysical Fields from Satellite Observations for 3D Radiative Effect Analysis*.

Trained on CloudSat profiles, CPDN generates vertical cloud cross sections from daytime Aqua MODIS observations and ERA5 profiles. The workflow shifts the MODIS strip across the satellite track and assembles the sections into 3D fields of liquid and ice water content (LWC and IWC) and effective radius (LER and IER).

![CPDN workflow from MODIS and ERA5 observations to cloud profiles and 3D fields](Figure1.png)

## Download

[Download the complete CPDN package (1.78 GB)](https://github.com/zrg0403/CPDN/releases/latest/download/CPDN.zip)

The release includes the source code, trained model weights, normalization statistics, and the input data and simulation results for both example cases. Extract `CPDN.zip` and open the folder containing `Code/` and `Example_Cases/`.

## Reproduce Figures 3–6 and S8

Leave `stage = 'plot'` in [Code/Run.py](Code/Run.py) and run the following command from the `CPDN/` root.

```bash
python Code/Run.py
```

Plotting reads the supplied results without loading the model or running SHDOM. It uses NumPy, SciPy, xarray with NetCDF support, Matplotlib, Cartopy, `cmaps`, `pyhdf` and `tqdm`. The figures use Times New Roman.

| Case | Scene | MODIS acquisition (UTC) | Center latitude | Figures |
| --- | --- | --- | --- | --- |
| `Case1` | Oceanic multilayer cloud | 2010-03-18 17:35 | 37°S | 3, 5, S8a–b |
| `Case2` | Continental cumulus | 2010-06-01 04:25 | 44°N | 4, 6, S8c–d |

A complete plotting run writes **40 PNG images** under `Example_Cases/Plot/`, 20 per case.

| Output folder | Contents | Files per case |
| --- | --- | --- |
| `Cases/` | MODIS true color, CloudSat and CPDN profiles, and 3D cloud fields | 6 PNGs |
| `DSR/` | Irradiance maps, 1D–3D differences and scatter plots | 12 PNGs |
| `Ensemble/` | Cloud water content (CWC) differences and ensemble spread | 2 PNGs |

## Repository layout

The following directory structure refers to the complete package available in GitHub Releases.

| Path | Contents |
| --- | --- |
| `Code/` | Workflow driver (`Run.py`), data preparation (`D1`–`D3`), model and reconstruction (`M0`–`M3`), plotting (`M4`) and radiative transfer (`M5`) |
| `Model/Net.pth` | Trained PyTorch checkpoint |
| `Model/model_config.yaml` | Reference for channel order, tensor shapes, architecture and model settings. The Python scripts define all runtime settings. |
| `Normalize/` | Training statistics in `cloudsat_modis_normalize.pkl` and `era5_normalize.pkl` |
| `Example_Cases/` | Observations, reconstructed clouds and simulation results |

## Example case files

Paths in this section are relative to `Example_Cases/`.

- `<case>` is `Case1` or `Case2`.
- `<domain>` is `Case1/Lat_-37.00` or `Case2/Lat_44.00`.
- `<id>` is the full `date` string for the case in `Code/Run.py`. Use the center latitude above for the domain folder, even when the latitude in `<id>` differs.

### Observations and surface data

| File or directory | Contents |
| --- | --- |
| `DataSet/<case>/cloudsat_*_modis_*.nc` | Collocated CloudSat profiles and MODIS strip |
| `DataSet/<case>/era5_cloudsat_*_modis_*.nc` | Along-track ERA5 temperature, relative humidity and pressure on the model levels |
| `DataSet/<case>/modis_YYYY.MM.DD.HH.MM.nc` | Processed MODIS swath for cross-track reconstruction |
| `DataSet/<case>/*.hdf` | Original MODIS radiance (`MYD021KM`), geolocation (`MYD03`) and cloud (`MYD06_L2`) granules. Keep the radiance file for the true-color plots. |
| `DataSet/ERA5/2010.nc` | Gridded ERA5 time subset for both overpasses, used to interpolate profiles at each cross-track shift |
| `RossLi/Case2/Lat_44.00/` | MCD43A1 tiles for the Ross–Li land surface model. Case1 uses an ocean surface model. |

### Cloud profiles and 3D fields

| File | Contents |
| --- | --- |
| `Profile_Ensemble/<case>/output_<id>.nc` | Ensemble-mean along-track profiles |
| `Profile_Ensemble/<case>/output_sample_<id>.nc` | Representative realization selected using the consensus cloud mask |
| `Profile_Ensemble/<case>/output_ensemble_<id>.nc` | Candidate profiles and selection flags for Figure S8 |
| `Concat/<domain>/domain.nc` | Gridded `lwc`, `iwc`, `ler` and `ier`, coordinates and distance to the nearest contributing profile |

At each along-track position, `member_status` is `1` for a selected member, `0` for an unselected member and `-1` for padding. Figure S8 shows CPDN minus CloudSat CWC and the CWC standard deviation across selected members.

Each 3D cloud variable has shape `(200, 200, 80)` in `(x_km, y_km, height)` order. Horizontal spacing is 1 km. The 80 levels span 0–18.96 km at 0.24 km intervals. Water content is in mg m⁻³ and effective radius in µm.

### Surface irradiance

`RTE/<domain>/Part/part.txt` and `RTE/<domain>/BRDF/brdf.txt` supply particle and surface reflection properties to SHDOM. Files named `DSR/<domain>/dsr_ipflag<mode>_sza<angle>.nc` store normalized downward surface fluxes at 0.47 µm. Mode `3` denotes 1D independent-column calculations and mode `0` denotes 3D radiative transfer.

For Figures 5 and 6, the code scales the flux by the broadband solar constant times the cosine of the solar zenith angle (SZA). This example gives scaled 3D irradiance in W m⁻² for Case1 at 20°. The transpose puts the axes in plotting order.

```python
import numpy as np
import xarray as xr

sza = 20
path = f"Example_Cases/DSR/Case1/Lat_-37.00/dsr_ipflag0_sza{sza}.nc"
with xr.open_dataset(path) as ds:
    dsr = ds["dsr"].values.astype(np.float64)
scaled_irradiance = dsr.T * 1367.0 * np.cos(np.deg2rad(sza))
```

## Regenerate and compare results

**Keep the first plotting run as a reference.** The scripts can skip existing results, and plotting overwrites earlier figures.

Create a new working directory with a copy of `Code/` and an empty `Example_Cases/`. For reconstruction, also copy `Model/` and `Normalize/` to the new root. Copy the following folders from the original `Example_Cases/` into the new one.

| Goal | Folders to copy | Stage order |
| --- | --- | --- |
| Reconstruct clouds and rerun radiative transfer | `DataSet/`, `RossLi/` | `cases` → `rte` → `plot` |
| Rerun radiative transfer on the supplied clouds | `DataSet/`, `RossLi/`, `Concat/`, `Profile_Ensemble/` | `rte` → `plot` |

In the new copy, set `stage` in `Code/Run.py` and rerun `python Code/Run.py` for each step.

1. `'cases'` loads `Model/Net.pth` and the normalization statistics. The default device is CUDA. This stage writes profiles to `Profile_Ensemble/`, intermediate cross sections to `Slice/` and assembled fields to `Concat/`. Even with identical model weights and initial noise, small numerical differences may arise across GPUs due to floating-point arithmetic.
2. `'rte'` requires `tcsh` and `mpirun`. Set `shdom_loc` to the [SHDOM](https://coloradolinux.com/shdom/) executable directory containing `sw_ice_scatter.db`. Adjust the worker counts in [M5_RTE_CPDN.py](Code/M5_RTE_CPDN.py) for your hardware. A full run produces 18 flux files per case, covering both modes at nine SZAs from 0° to 80° in 10° increments.
3. `'plot'` regenerates the figures from the results in the new copy.

### Check the results

Compare the four cloud variables in `domain.nc`, then compare `dsr` at matching modes and angles. New runs also produce files such as `y_<id>.nc` and `brdf.nc` that plotting does not require.

Check the scatter plots in Figures 5 and 6 at 20°, 50° and 80°. Each plot reports RMSE, MBE, NRMSE, NMBE and the correlation coefficient (R) for pixels with complete direct-beam paths.

Signed irradiance differences are 1D minus 3D. NRMSE is normalized by 1367 cos(SZA) and NMBE by the mean 3D irradiance. Both are expressed as percentages.

## Optional training

The example release excludes the full training and validation datasets. To prepare them, configure and run `Code/D1_CloudSat_MODIS.py` followed by `Code/D2_ERA5.py`. Use a separate copy because these scripts recompute the statistics in `Normalize/`. The `'train'` stage reads `DataSet/CloudSat_MODIS/` and `DataSet/ERA5_MODIS/` at the project root and saves checkpoints in `Save/Net/`.

## Source data

- CloudSat R05 [2B-CWC-RVOD](https://www.cloudsat.cira.colostate.edu/data-products/2b-cwc-rvod) and [2C-ICE](https://www.cloudsat.cira.colostate.edu/data-products/2c-ice)
- Aqua MODIS MYD021KM, MYD03 and MYD06_L2, and Terra/Aqua MODIS MCD43A1 via [NASA Earthdata](https://search.earthdata.nasa.gov/search)
- [ERA5 pressure-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels) from the Copernicus Climate Data Store

Please cite the original data products and follow each provider’s terms of use.

## Contact

For questions regarding the code or data, please contact zrg0403@outlook.com.
