"""
Run a CPDN workflow stage for training or for the two example cases.

Set stage below to select training, cloud reconstruction, radiative transfer,
or plotting. The default stage, 'plot', reads the supplied results from
Example_Cases and reproduces the panels of Figures 3–6 and S8.

Training requires the full matched data and normalization parameters.
For case reconstruction, provide the normalization parameters, the model
checkpoint in Model/Net.pth, and the case data. To rerun the radiative
transfer calculations, configure the SHDOM executable directory.
"""
import os

# Project root, one level above the directory containing this script.
abspath = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

# Original MODIS archive and matched datasets for training and validation.
modis_loc = '/MODIS'
cloudsat_modis_loc = abspath + '/DataSet/CloudSat_MODIS'
era5_loc = abspath + '/DataSet/ERA5_MODIS'

# Normalization parameters shared by training and inference.
normalize_loc = abspath + '/Normalize'

# Training logs and checkpoints.
save_loc = abspath + '/Save'

# Directory containing the SHDOM executables.
shdom_loc = '/SHDOM'

# Inputs and saved results for the two representative cases.
case_loc = abspath + '/Example_Cases'
# Gridded ERA5 time subset for both cases.
era5_concat_loc = case_loc + '/DataSet/ERA5'

# The first entry in center_lat_list sets the domain center in degrees latitude.
cases_dic_list = [{'name':'Case1', 'date':'cloudsat_2010.03.18.16.58_modis_2010.03.18.17.35_lat_-33_lon_309_1', 'center_lat_list':[-37]}, \
                  {'name':'Case2', 'date':'cloudsat_2010.06.01.03.27_modis_2010.06.01.04.25_lat_40_lon_134_1', 'center_lat_list':[44]}]

if __name__ == '__main__':
    # Model training and inference settings
    # Run identifiers used in checkpoint filenames.
    group = 1
    num = 1

    # Training parameters.
    epoch_num = 60
    batch_size = 24
    sample_len = 10
    lr = 0.0001
    num_workers = 8

    # Use index 0 to start training or 1 to resume from the previous checkpoint.
    load = '{0}'.format('False', 'True')

    # Use index 0 for CPU or 1 for CUDA.
    device = '{1}'.format('cpu', 'cuda')

    # Workflow stage
    # 'train'  Train and validate CPDN.
    # 'cases'  Generate along-track profiles and reconstruct both 3D cloud fields.
    # 'rte'    Run 1D and 3D radiative transfer for the two cases.
    # 'plot'   Reproduce Figures 3–6 and S8 from the supplied results.
    stage = 'plot'

    if stage in ('train', 'cases'):
        import M1_Data
        import M2_Net
        import M3_Train

    if stage == 'train':
        M3_Train.train(M1_Data, M2_Net, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, group, num, epoch_num, batch_size, sample_len, lr, num_workers, load, device)
    elif stage == 'cases':
        for cases_dic in cases_dic_list:
            center_lat = cases_dic['center_lat_list'][0]
            # Generate the along-track ensemble.
            M3_Train.test(M1_Data, M2_Net, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, case_loc, device, 'cases', cases_dic)
            # Shift the MODIS strip across the track to generate vertical cross sections.
            M3_Train.test(M1_Data, M2_Net, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, case_loc, device, '3d', cases_dic, center_lat)
            # Map the sections to a horizontal grid with 1 km spacing.
            M3_Train.test_concat(case_loc, cases_dic, center_lat)
    elif stage == 'rte':
        import M5_RTE_CPDN
        M5_RTE_CPDN.rte(case_loc + '/DataSet', case_loc, shdom_loc)
    elif stage == 'plot':
        import M4_Plot
        for cases_dic in cases_dic_list:
            M4_Plot.plot_conclusion(case_loc, cases_dic, cases_dic['center_lat_list'][0])
    else:
        raise ValueError(f'Unknown stage: {stage}')