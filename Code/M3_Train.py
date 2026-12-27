"""
Train CPDN, generate cloud profiles, and assemble 3D cloud fields.

The training loss combines noise prediction with a time-dependent cloud
water path (CWP) constraint. DDIM sampling generates profiles conditioned
on MODIS and ERA5 observations.

Along-track inference combines overlapping windows. For 3D reconstruction,
the model samples an ensemble for each shifted MODIS strip. Both workflows
rank candidates by predicted CWP and use phase-specific votes and means.
The assembly step maps the resulting profiles to a 1 km horizontal grid.
"""
import os
import glob
import time
import math
import torch
import pickle
import random
import numpy as np
import xarray as xr
from tqdm import tqdm
from scipy.spatial import cKDTree
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import gaussian_filter

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True

class DiffusionConfig:
    timesteps = 1000
    image_size = [256, 80]       # Along-track positions and vertical levels
    in_channels = 4              # LWC, IWC, LER, and IER

def cosine_beta_schedule(config, s:float = 0.008):
    # Use the cosine noise schedule of Nichol and Dhariwal.
    T = config.timesteps
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / float(T)) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = betas.clamp(min = 0.0, max = 0.999)
    return betas

class GaussianDiffusion:
    def __init__(self, timesteps):
        self.timesteps = timesteps
        config = DiffusionConfig()
        config.timesteps = timesteps
        betas = cosine_beta_schedule(config)
        self.betas = betas
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis = 0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
    # Select the coefficient for each sample and broadcast it across the field.
    def _extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.to(t.device).gather(0, t).float()
        out = out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
        return out
    # Sample the noisy profile directly at time step t.
    def q_sample(self, x_start, t, noise = None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    # Recover the clean profile estimate from the predicted noise.
    def predict_start_from_noise(self, x_t, t, noise):
        return (self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise)
    # Return the reference and predicted noise and, optionally, the clean estimate.
    def train_model(self, model, x_start, t, cond, return_x_recon = False, clip_x_recon = True):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise = noise)
        pred_noise = model(x_noisy, t, cond)
        if return_x_recon:
            x_recon = self.predict_start_from_noise(x_noisy, t, pred_noise)
            if clip_x_recon:
                x_recon = torch.clamp(x_recon, min = -1.0, max = 1.0)
            return noise, pred_noise, x_recon
        return noise, pred_noise
    # With eta set to zero, DDIM is deterministic for a fixed initial noise field.
    @torch.no_grad()
    def ddim_sample(self, model, cond, image_size, batch_size, channels, ddim_timesteps = 50, ddim_discr_method = 'uniform', ddim_eta = 0.0, clip_denoised = True, sample_rand = None):
        if ddim_timesteps > self.timesteps:
            raise ValueError(f'ddim_timesteps={ddim_timesteps} cannot be larger than training timesteps={self.timesteps}.')
        if ddim_discr_method == 'uniform':
            c = self.timesteps // ddim_timesteps
            if c < 1:
                raise ValueError(f'Invalid DDIM stride c={c}. self.timesteps={self.timesteps}, ddim_timesteps={ddim_timesteps}')
            ddim_timestep_seq = np.asarray(list(range(0, self.timesteps, c)), dtype = np.int64)
            ddim_timestep_seq = ddim_timestep_seq + 1
        elif ddim_discr_method == 'quad':
            ddim_timestep_seq = (np.linspace(0, np.sqrt(self.timesteps * 0.8), ddim_timesteps) ** 2).astype(np.int64)
            ddim_timestep_seq = ddim_timestep_seq + 1
        else:
            raise NotImplementedError(f'There is no ddim discretization method called "{ddim_discr_method}"')
        ddim_timestep_seq = np.clip(ddim_timestep_seq, 0, self.timesteps - 1).astype(np.int64)
        # A uniform stride can produce more steps than requested.
        if len(ddim_timestep_seq) > ddim_timesteps:
            ddim_timestep_seq = ddim_timestep_seq[:ddim_timesteps]
        ddim_timesteps_actual = len(ddim_timestep_seq)
        ddim_timestep_prev_seq = np.append(np.array([0], dtype = np.int64), ddim_timestep_seq[:-1])
        device = next(model.parameters()).device
        if sample_rand is None:
            sample_img = torch.randn((batch_size, channels, image_size[0], image_size[1]), device = device)
        else:
            sample_img = sample_rand.to(device)
        for i in tqdm(reversed(range(0, ddim_timesteps_actual)), desc = 'sampling loop time step', total = ddim_timesteps_actual, disable = True):
            t = torch.full((batch_size,), int(ddim_timestep_seq[i]), device = device, dtype = torch.long)
            prev_t = torch.full((batch_size,), int(ddim_timestep_prev_seq[i]), device = device, dtype = torch.long)
            alpha_cumprod_t = self._extract(self.alphas_cumprod, t, sample_img.shape)
            alpha_cumprod_t_prev = self._extract(self.alphas_cumprod, prev_t, sample_img.shape)            
            pred_noise = model(sample_img, t, cond)
            pred_x0 = (sample_img - torch.sqrt(1.0 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_cumprod_t)
            if clip_denoised:
                pred_x0 = torch.clamp(pred_x0, min = -1.0, max = 1.0)
            sigmas_t = ddim_eta * torch.sqrt((1.0 - alpha_cumprod_t_prev) / (1.0 - alpha_cumprod_t) * (1.0 - alpha_cumprod_t / alpha_cumprod_t_prev))
            pred_dir_coef = 1.0 - alpha_cumprod_t_prev - sigmas_t ** 2
            pred_dir_coef = torch.clamp(pred_dir_coef, min = 0.0)
            pred_dir_xt = torch.sqrt(pred_dir_coef) * pred_noise
            sample_img = (torch.sqrt(alpha_cumprod_t_prev) * pred_x0 + pred_dir_xt + sigmas_t * torch.randn_like(sample_img))
        return sample_img

def loss_cwp_from_xrecon(x_recon, modis_cwp_norm, cloudsat_var_mean_list, cloudsat_var_std_list, cloudsat_var_max_list, cloudsat_var_min_list, cwp_mean, cwp_std, cwp_max, cwp_min, dz = 240.0):
    """
    Compute the column water path loss from reconstructed cloud profiles.

    The four channels in x_recon are LWC, IWC, LER, and IER. Restore
    physical units and apply softplus to each water content
    separately. Integrate their sum in mg m^-3 over layers of
    thickness dz in meters to obtain CWP in g m^-2.

    Return the unmasked mean squared error and the predicted CWP
    in normalized and physical units. The training and
    validation loops apply the MODIS validity mask.
    """
    def revert_normalize_torch(x_norm, var_mean, var_std, var_max, var_min, eps = 1e-12):
        """Restore physical units to a (batch, channel, position, height) tensor."""
        def _to_channel_param(x, device, dtype, channels):
            x = torch.as_tensor(x, device = device, dtype = dtype)
            if x.ndim == 0:
                x = x.repeat(channels)
            return x.view(1, channels, 1, 1)
        device = x_norm.device
        dtype = x_norm.dtype
        channels = x_norm.shape[1]
        var_mean = _to_channel_param(var_mean, device, dtype, channels)
        var_std = _to_channel_param(var_std, device, dtype, channels)
        var_max = _to_channel_param(var_max, device, dtype, channels)
        var_min = _to_channel_param(var_min, device, dtype, channels)
        x_scaled = (x_norm / 0.95 + 1.0) / 2.0
        x_std = x_scaled * (var_max - var_min + eps) + var_min
        x_arcsinh = x_std * (var_std + eps) + var_mean
        x_phys = torch.sinh(x_arcsinh)
        return x_phys
    def convert_normalize_torch(x_phys, mean, std, max_value, min_value, eps = 1e-12):
        """Normalize column CWP using the same transform as the MODIS data loader."""
        device = x_phys.device
        dtype = x_phys.dtype
        mean = torch.as_tensor(mean, device = device, dtype = dtype)
        std = torch.as_tensor(std, device = device, dtype = dtype)
        max_value = torch.as_tensor(max_value, device = device, dtype = dtype)
        min_value = torch.as_tensor(min_value, device = device, dtype = dtype)
        invalid = (~torch.isfinite(x_phys)) | (x_phys <= 0)
        x = x_phys.clone()
        x[invalid] = 0.0
        x = torch.asinh(x)
        x = (x - mean) / (std + eps)
        # The data loader clips only the lower bound before rescaling.
        x = torch.clamp(x, min = min_value)
        x = (x - min_value) / (max_value - min_value + eps)
        x = ((x * 2.0) - 1.0) * 0.95
        x[invalid] = -1.0
        return x
    x_recon = torch.clamp(x_recon, min = -1.0, max = 1.0)
    modis_cwp_norm = modis_cwp_norm.to(device = x_recon.device, dtype = x_recon.dtype)
    x_recon_phys = revert_normalize_torch(x_recon, cloudsat_var_mean_list[:4], cloudsat_var_std_list[:4], cloudsat_var_max_list[:4], cloudsat_var_min_list[:4])
    tau = 1.0  # Softplus scale in mg m^-3
    lwc_phys = tau * F.softplus(x_recon_phys[:, 0, :, :] / tau)
    iwc_phys = tau * F.softplus(x_recon_phys[:, 1, :, :] / tau)
    cwc_phys = lwc_phys + iwc_phys
    pred_cwp_g = cwc_phys.sum(dim = -1) * dz / 1000.0
    pred_cwp_norm = convert_normalize_torch(pred_cwp_g, cwp_mean, cwp_std, cwp_max, cwp_min)
    loss_cwp = F.mse_loss(pred_cwp_norm, modis_cwp_norm)
    return loss_cwp, pred_cwp_norm, pred_cwp_g

def physics_weight(t, t_phys_max = 500, w0 = 0.1):
    """
    Reduce the CWP weight linearly from w0 to zero at t_phys_max.

    Later diffusion steps receive zero weight.
    """
    t = t.float()
    w = w0 * (1.0 - t / float(t_phys_max))
    w = torch.clamp(w, min = 0.0, max = w0)
    return w

def train(M1_Data, M2_Net, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, group, num, epoch_num, batch_size, sample_len, lr, num_workers, load, device):
    savename = 'Net_{0}_{1}'.format(group, num)
    if os.path.exists(save_loc + '/Net') == False:
        os.makedirs(save_loc + '/Net')
    if os.path.exists(save_loc + '/Pickle') == False:
        os.makedirs(save_loc + '/Pickle')
    cloudsat_modis_normalize_dic = pickle.load(open(normalize_loc + '/cloudsat_modis_normalize.pkl', 'rb'))
    cloudsat_var_name_list = ['lwc', 'iwc', 'ler', 'ier']
    cloudsat_var_mean_list = []
    cloudsat_var_std_list = []
    cloudsat_var_max_list = []
    cloudsat_var_min_list = []
    for cloudsat_var_name in cloudsat_var_name_list:
        cloudsat_var_mean_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['mean'])
        cloudsat_var_std_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['std'])
        cloudsat_var_max_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['max'])
        cloudsat_var_min_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['min'])
    cloudsat_var_mean_list = np.array(cloudsat_var_mean_list, dtype = np.float32)
    cloudsat_var_std_list = np.array(cloudsat_var_std_list, dtype = np.float32)
    cloudsat_var_max_list = np.array(cloudsat_var_max_list, dtype = np.float32)
    cloudsat_var_min_list = np.array(cloudsat_var_min_list, dtype = np.float32)
    cwp_mean = np.float32(cloudsat_modis_normalize_dic['cwp']['mean'])
    cwp_std = np.float32(cloudsat_modis_normalize_dic['cwp']['std'])
    cwp_max = np.float32(cloudsat_modis_normalize_dic['cwp']['max'])
    cwp_min = np.float32(cloudsat_modis_normalize_dic['cwp']['min'])
    cwp_channel_index = 18
    cwp_center_index = 64
    dz = 240.0
    dataloader_train = DataLoader(dataset = M1_Data.Data(modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, 'train'), \
                                  batch_size = batch_size, shuffle = True, drop_last = True, num_workers = num_workers, pin_memory = True, prefetch_factor = 4, persistent_workers = True)
    dataloader_val = DataLoader(dataset = M1_Data.Data(modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, 'val'), \
                                batch_size = batch_size // 4, shuffle = False, drop_last = False, num_workers = num_workers, pin_memory = True, prefetch_factor = 4, persistent_workers = True)
    config = DiffusionConfig()
    gaussian_diffusion = GaussianDiffusion(timesteps = config.timesteps)
    net = M2_Net.CondDiffusionModel()
    if device == 'cuda':
        net = torch.nn.DataParallel(net)
    optimizer = torch.optim.Adam(params = net.parameters(), lr = lr)
    if load == 'True':
        netpath = save_loc + '/Net/Net_{0}_{1}.pth'.format(group, num - 1)
        net.load_state_dict(torch.load(netpath)['net'])
        optimizer.load_state_dict(torch.load(netpath)['optimizer'])
    net.to(device)
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)
    train_loss = []
    val_loss = []
    val_y = []
    val_output = []
    endtime = time.time()
    for epoch in range(epoch_num):
        net.train()
        for batch, (cond, y, era5) in enumerate(dataloader_train):
            cond = cond.to(device)
            y = y.to(device)
            era5 = era5.to(device)
            t = torch.randint(0, config.timesteps, (y.size(0),), device = device)
            noise, pred_noise, x_recon = gaussian_diffusion.train_model(net, y, t, [cond, era5], return_x_recon = True, clip_x_recon = True)
            loss_noise_map = F.mse_loss(pred_noise, noise, reduction = 'none')
            loss_noise_sample = loss_noise_map.mean(dim = (1, 2, 3))
            modis_cwp_norm = cond[:, cwp_channel_index, :, cwp_center_index]
            _, pred_cwp_norm, _ = loss_cwp_from_xrecon(x_recon = x_recon, modis_cwp_norm = modis_cwp_norm, \
                                                                       cloudsat_var_mean_list = cloudsat_var_mean_list, cloudsat_var_std_list = cloudsat_var_std_list, \
                                                                       cloudsat_var_max_list = cloudsat_var_max_list, cloudsat_var_min_list = cloudsat_var_min_list, \
                                                                       cwp_mean = cwp_mean, cwp_std = cwp_std, cwp_max = cwp_max, cwp_min = cwp_min, dz = dz)
            cwp_positive_mask = (modis_cwp_norm > (-1.0 + 1e-6))
            cwp_error = (pred_cwp_norm - modis_cwp_norm) ** 2
            # Masked columns contribute zero to the mean over all 256 positions.
            loss_cwp_sample = (cwp_error * cwp_positive_mask.to(cwp_error.dtype)).mean(dim = 1)
            w_phys = physics_weight(t, t_phys_max = 500, w0 = 0.1)
            loss = (loss_noise_sample + w_phys * loss_cwp_sample).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            duration = time.time() - endtime
            endtime = time.time()
            print('train, epoch= {0}, batch= {1}, loss= {2:.5f}, loss_noise= {3:.5f}, loss_cwp= {4:.5f}, w_phys= {5:.3f}, time= {6:.2f}s'\
                  .format(epoch + 1, batch + 1, loss.item(), loss_noise_sample.mean().item(), loss_cwp_sample.mean().item(), w_phys.mean().item(), duration))
        net.eval()
        loss_list = []
        with torch.no_grad():
            for batch, (cond, y, era5) in enumerate(dataloader_val):
                cond = cond.to(device)
                y = y.to(device)
                era5 = era5.to(device)
                t = torch.randint(0, config.timesteps, (y.size(0),), device = device)
                noise, pred_noise, x_recon = gaussian_diffusion.train_model(net, y, t, [cond, era5], return_x_recon = True, clip_x_recon = True)
                loss_noise_map = F.mse_loss(pred_noise, noise, reduction = 'none')
                loss_noise_sample = loss_noise_map.mean(dim = (1, 2, 3))
                modis_cwp_norm = cond[:, cwp_channel_index, :, cwp_center_index]
                _, pred_cwp_norm, _ = loss_cwp_from_xrecon(x_recon = x_recon, modis_cwp_norm = modis_cwp_norm, \
                                                                           cloudsat_var_mean_list = cloudsat_var_mean_list, cloudsat_var_std_list = cloudsat_var_std_list, \
                                                                           cloudsat_var_max_list = cloudsat_var_max_list, cloudsat_var_min_list = cloudsat_var_min_list, \
                                                                           cwp_mean = cwp_mean, cwp_std = cwp_std, cwp_max = cwp_max, cwp_min = cwp_min, dz = dz)
                cwp_positive_mask = (modis_cwp_norm > (-1.0 + 1e-6))
                cwp_error = (pred_cwp_norm - modis_cwp_norm) ** 2
                loss_cwp_sample = (cwp_error * cwp_positive_mask.to(cwp_error.dtype)).mean(dim = 1)
                w_phys = physics_weight(t, t_phys_max = 500, w0 = 0.1)
                loss = (loss_noise_sample + w_phys * loss_cwp_sample).mean()
                loss_list.append(loss.item())
                duration = time.time() - endtime
                endtime = time.time()
                print('val, epoch= {0}, batch= {1}, loss= {2:.5f}, loss_noise= {3:.5f}, loss_cwp= {4:.5f}, w_phys= {5:.3f}, time= {6:.2f}s'\
                      .format(epoch + 1, batch + 1, loss.item(), loss_noise_sample.mean().item(), loss_cwp_sample.mean().item(), w_phys.mean().item(), duration))
                if (epoch == epoch_num - 1):
                    era5 = torch.repeat_interleave(era5, sample_len, dim = 0)
                    cond = torch.repeat_interleave(cond, sample_len, dim = 0)
                    y = torch.repeat_interleave(y, sample_len, dim = 0)
                    output = gaussian_diffusion.ddim_sample(net, [cond, era5], config.image_size, batch_size = y.shape[0], channels = config.in_channels, ddim_timesteps = 50)
                    y = y.detach().cpu().numpy()
                    output = output.detach().cpu().numpy()
                    y = y.reshape(y.shape[0] // sample_len, sample_len, config.in_channels, config.image_size[0], config.image_size[1])
                    output = output.reshape(output.shape[0] // sample_len, sample_len, config.in_channels, config.image_size[0], config.image_size[1])
                    y = np.mean(y, axis = 1).reshape(y.shape[0], 1, y.shape[2], y.shape[3], y.shape[4])
                    val_y.append(y)
                    val_output.append(output)
            val_loss.append(np.mean(np.array(loss_list), axis = 0))
    torch.save({'net':net.state_dict(), 'optimizer':optimizer.state_dict()}, save_loc + '/Net/{0}.pth'.format(savename))
    train_loss = np.array(train_loss)
    val_loss = np.array(val_loss)
    val_y = np.concatenate(val_y, axis = 0)
    val_output = np.concatenate(val_output, axis = 0)
    dic = {'train_loss':train_loss, 'val_loss':val_loss, 'val_y':val_y, 'val_output':val_output}
    file = open(save_loc + '/Pickle/{0}.pkl'.format(savename), 'wb')
    pickle.dump(dic, file)
    file.close()

def test(M1_Data, M2_Net, modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, device, mode, cases_dic = None, center_lat = None):
    def _cwc_mask_match(pred, target):
        """
        Rank a candidate cloud mask against the ensemble consensus.

        Minimize false positives first. Break ties by minimizing false
        negatives. Larger tuples indicate better matches.
        """
        pred = np.asarray(pred, dtype = bool)
        target = np.asarray(target, dtype = bool)
        false_positive = np.logical_and(pred, ~target).sum()
        false_negative = np.logical_and(~pred, target).sum()
        no_false_positive = (false_positive == 0)
        return (int(no_false_positive), -int(false_positive), -int(false_negative))
    def revert_normalize(var_name_list, var, var_mean, var_std, var_max, var_min):
        """
        Restore CloudSat targets to physical units without upper clipping.

        Set nonfinite values and normalized values at or below -1 to zero.
        """
        var = np.asarray(var, dtype = np.float32).copy()
        var_mean = var_mean.reshape(var_mean.shape[0], 1, 1)
        var_std = var_std.reshape(var_std.shape[0], 1, 1)
        var_max = var_max.reshape(var_max.shape[0], 1, 1)
        var_min = var_min.reshape(var_min.shape[0], 1, 1)
        invalid = (~np.isfinite(var)) | (var <= -1.0)
        var[~np.isfinite(var)] = -1.0
        var = ((var / 0.95) + 1.0) / 2.0
        var = (var * (var_max - var_min)) + var_min
        var = (var * var_std) + var_mean
        for var_name_num, var_name in enumerate(var_name_list):
            var[var_name_num] = np.sinh(var[var_name_num])
        var[invalid] = 0.0
        var[~np.isfinite(var)] = 0.0
        return var.astype(np.float32)
    def revert_normalize_model_output(var_name_list, var, var_mean, var_std, var_max, var_min, invalid_threshold = -0.95):
        """
        Convert a copy of the model output to physical units.

        Clip normalized values to [-1, 1] before inversion. Set nonfinite
        values and values at or below invalid_threshold to zero in the result.
        """
        var = np.asarray(var, dtype = np.float32).copy()
        invalid = (var <= invalid_threshold) | (~np.isfinite(var))
        var_mean = var_mean.reshape(var_mean.shape[0], 1, 1)
        var_std = var_std.reshape(var_std.shape[0], 1, 1)
        var_max = var_max.reshape(var_max.shape[0], 1, 1)
        var_min = var_min.reshape(var_min.shape[0], 1, 1)
        var[~np.isfinite(var)] = -1.0
        var = np.clip(var, -1.0, 1.0)
        var = ((var / 0.95) + 1) / 2
        var = (var * (var_max - var_min)) + var_min
        var = (var * var_std) + var_mean
        for var_name_num, var_name in enumerate(var_name_list):
            var[var_name_num] = np.sinh(var[var_name_num])
        var[invalid] = 0.0
        var[~np.isfinite(var)] = 0.0
        return var.astype(np.float32)
    def revert_normalize_single(var_norm, mean, std, max_value, min_value):
        """Restore a single MODIS variable, such as CWP, to physical units."""
        var_norm = np.asarray(var_norm, dtype = np.float32).copy()
        invalid = (~np.isfinite(var_norm)) | (var_norm <= -1.0)
        var_norm[~np.isfinite(var_norm)] = -1.0
        x = ((var_norm / 0.95) + 1.0) / 2.0
        x = x * (max_value - min_value) + min_value
        x = x * std + mean
        x = np.sinh(x)
        x[invalid] = 0.0
        x[~np.isfinite(x)] = 0.0
        return x.astype(np.float32)
    def _select_representative_profile(cand_outputs, cand_mask_lwc, cand_mask_iwc, cand_starts, mask_target_lwc, mask_target_iwc, total_len, height_len, profile_stride, transition_band):
        """
        Select a representative realization for each along-track block.

        Rank the candidate cloud masks against the consensus,
        breaking ties by coverage. Blend adjacent blocks in
        normalized units across the transition band.
        """
        output_sample = np.full([4, total_len, height_len], np.nan, dtype = np.float32)
        num_windows = len(cand_outputs)
        for block_l in range(0, total_len, profile_stride):
            block_r = min(block_l + profile_stride, total_len)
            full_cover_ids = []
            overlap_ids = []
            for i in range(num_windows):
                s = cand_starts[i]
                e = s + 256
                if s <= block_l and e >= block_r:
                    full_cover_ids.append(i)
                if not (e <= block_l or s >= block_r):
                    overlap_ids.append(i)
            candidate_ids = full_cover_ids if len(full_cover_ids) > 0 else overlap_ids
            best_idx = None
            best_key = None
            best_cov = -1
            for i in candidate_ids:
                s = cand_starts[i]
                e = s + 256
                ov_l = max(block_l, s)
                ov_r = min(block_r, e)
                if ov_l >= ov_r:
                    continue
                local_l = ov_l - s
                local_r = ov_r - s
                pred_mask_lwc = cand_mask_lwc[i][local_l:local_r]
                pred_mask_iwc = cand_mask_iwc[i][local_l:local_r]
                gt_mask_lwc = mask_target_lwc[ov_l:ov_r]
                gt_mask_iwc = mask_target_iwc[ov_l:ov_r]
                pred_mask_cwc = (pred_mask_lwc | pred_mask_iwc)
                gt_mask_cwc = (gt_mask_lwc | gt_mask_iwc)
                match_key = _cwc_mask_match(pred_mask_cwc, gt_mask_cwc)
                cov = ov_r - ov_l
                if (best_key is None or match_key > best_key or (match_key == best_key and cov > best_cov)):
                    best_key = match_key
                    best_cov = cov
                    best_idx = i
            if best_idx is None:
                continue
            s = cand_starts[best_idx]
            e = s + 256
            core_l = max(block_l, s)
            core_r = min(block_r, e)
            if core_l >= core_r:
                continue
            if block_l == 0:
                output_sample[:, core_l:core_r] = cand_outputs[best_idx][:, core_l - s:core_r - s]
                continue
            # Blend adjacent blocks only where both windows have valid values.
            boundary = block_l
            blend_l = max(boundary - transition_band, 0)
            blend_r = min(boundary + transition_band, total_len)
            prev_band = output_sample[:, blend_l:blend_r].copy()
            curr_band = np.full_like(prev_band, np.nan)
            cur_l = max(blend_l, s)
            cur_r = min(blend_r, e)
            if cur_l < cur_r:
                curr_band[:, cur_l - blend_l:cur_r - blend_l] = cand_outputs[best_idx][:, cur_l - s:cur_r - s]
            alpha = np.linspace(0.0, 1.0, blend_r - blend_l, endpoint = True, dtype = np.float32)[None, :, None]
            prev_valid = np.isfinite(prev_band) & (prev_band > -0.95)
            curr_valid = np.isfinite(curr_band) & (curr_band > -0.95)
            blended = np.where(prev_valid & curr_valid, prev_band * (1.0 - alpha) + curr_band * alpha, np.where(curr_valid, curr_band, prev_band))
            blended[~np.isfinite(blended)] = np.nan
            output_sample[:, blend_l:blend_r] = blended
            write_l = max(core_l, blend_r)
            write_r = core_r
            if write_l < write_r:
                output_sample[:, write_l:write_r] = cand_outputs[best_idx][:, write_l - s:write_r - s]
        return output_sample
    def _save_profile_nc(output_arr, cloudsat_lat_arr, cloudsat_lon_arr, save_path):
        output_arr = output_arr.astype(np.float32)
        cloudsat_lat_arr = cloudsat_lat_arr.astype(np.float32)
        cloudsat_lon_arr = cloudsat_lon_arr.astype(np.float32)
        ds = xr.Dataset({
            'lwc':(('point', 'cloudsat_height'), output_arr[0]), 'iwc':(('point', 'cloudsat_height'), output_arr[1]), 'ler':(('point', 'cloudsat_height'), output_arr[2]), 'ier':(('point', 'cloudsat_height'), output_arr[3]), \
            'cloudsat_lat':('point', cloudsat_lat_arr), 'cloudsat_lon':('point', cloudsat_lon_arr), \
        }, coords = {'point':np.arange(output_arr.shape[1]), 'cloudsat_height':np.arange(output_arr.shape[2])})
        ds.to_netcdf(save_path)
    def _save_ensemble_nc(cand_outputs_phys, cand_starts, cand_mask_lwc, cand_mask_iwc, selected_in_window, cloudsat_lat, cloudsat_lon, save_path):
        _, _, window_size, n_height = cand_outputs_phys.shape
        n_point = cloudsat_lat.size
        member_slot = np.zeros(n_point, dtype = np.int32)
        for start in cand_starts:
            member_slot[start:start + window_size] += 1
        n_member = int(member_slot.max())
        profiles = np.full((4, n_member, n_point, n_height), np.nan, dtype = np.float32)
        member_status = np.full((n_member, n_point), -1, dtype = np.int8)
        member_slot.fill(0)
        for i, start in enumerate(cand_starts):
            point_idx = np.arange(start, start + window_size)
            slot_idx = member_slot[point_idx]
            local_mask = np.stack((cand_mask_lwc[i], cand_mask_iwc[i], cand_mask_lwc[i], cand_mask_iwc[i]))
            profiles[:, slot_idx, point_idx, :] = np.where(local_mask, cand_outputs_phys[i], 0.0)
            member_status[slot_idx, point_idx] = selected_in_window[i]
            member_slot[point_idx] += 1
        dims = ('member', 'point', 'cloudsat_height')
        ds = xr.Dataset({
            'lwc':(dims, profiles[0], {'units':'mg m-3'}), 'iwc':(dims, profiles[1], {'units':'mg m-3'}), 'ler':(dims, profiles[2], {'units':'um'}), 'ier':(dims, profiles[3], {'units':'um'}), \
            'member_status':(('member', 'point'), member_status, {'flag_values':np.array([-1, 0, 1], dtype = np.int8), 'flag_meanings':'padding not_selected selected'}), \
            'cloudsat_lat':('point', cloudsat_lat), 'cloudsat_lon':('point', cloudsat_lon),
        }, coords = {'member':np.arange(n_member), 'point':np.arange(n_point), 'cloudsat_height':np.arange(n_height)})
        engines = xr.backends.list_engines()
        engine = next((name for name in ('netcdf4', 'h5netcdf') if name in engines), None)
        encoding = {name:{'zlib':True, 'complevel':2} for name in ('lwc', 'iwc', 'ler', 'ier', 'member_status')} if engine is not None else {}
        ds.to_netcdf(save_path, engine = engine, encoding = encoding)
    if mode == '2d':
        output_loc = save_loc + f'/Test_2d'
    elif mode == 'cases':
        cases_name = cases_dic['name']
        output_loc = save_loc + f'/Profile_Ensemble/{cases_name}'
    elif mode == '3d':
        cases_name = cases_dic['name']
        output_loc = save_loc + f'/Slice/{cases_name}/Lat_{center_lat:.2f}'
    else:
        raise ValueError(f'Unknown test mode: {mode}')
    os.makedirs(output_loc, exist_ok = True)
    cloudsat_modis_normalize_dic = pickle.load(open(normalize_loc + '/cloudsat_modis_normalize.pkl', 'rb'))
    cloudsat_var_name_list = ['lwc', 'iwc', 'ler', 'ier']
    cloudsat_var_mean_list = []
    cloudsat_var_std_list = []
    cloudsat_var_max_list = []
    cloudsat_var_min_list = []
    for cloudsat_var_name in cloudsat_var_name_list:
        cloudsat_var_mean_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['mean'])
        cloudsat_var_std_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['std'])
        cloudsat_var_max_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['max'])
        cloudsat_var_min_list.append(cloudsat_modis_normalize_dic[cloudsat_var_name]['min'])
    cloudsat_var_mean_list = np.array(cloudsat_var_mean_list)
    cloudsat_var_std_list = np.array(cloudsat_var_std_list)
    cloudsat_var_max_list = np.array(cloudsat_var_max_list)
    cloudsat_var_min_list = np.array(cloudsat_var_min_list)
    cwp_mean = cloudsat_modis_normalize_dic['cwp']['mean']
    cwp_std = cloudsat_modis_normalize_dic['cwp']['std']
    cwp_max = cloudsat_modis_normalize_dic['cwp']['max']
    cwp_min = cloudsat_modis_normalize_dic['cwp']['min']
    cwp_channel_index = 18
    cwp_center_index = 64
    dataloader_test = DataLoader(dataset = M1_Data.Data(modis_loc, cloudsat_modis_loc, era5_loc, era5_concat_loc, normalize_loc, save_loc, f'test_{mode}', cases_dic, center_lat), \
                                 batch_size = 1, shuffle = False, drop_last = False, num_workers = 8)
    config = DiffusionConfig()
    gaussian_diffusion = GaussianDiffusion(timesteps = config.timesteps)
    net = M2_Net.CondDiffusionModel()
    if device == 'cuda':
        net = torch.nn.DataParallel(net)
    netpath = os.path.join(os.path.dirname(os.path.abspath(save_loc)), 'Model', 'Net.pth')
    net.load_state_dict(torch.load(netpath)['net'])
    net.to(device)
    net.eval()
    window_bs = 100
    profile_stride = 128
    transition_band = profile_stride // 2
    # A phase requires both its water content and effective radius to pass the cutoff.
    local_cloud_vote_threshold = 1
    # Apply the consensus threshold separately to liquid and ice.
    base_cloud_vote_threshold = 0.5
    # Retain up to this many candidates per column, ranked by predicted CWP.
    cwp_select_top_k = 16
    if mode in ('2d', 'cases'):
        with torch.no_grad():
            for batch, (x_windows, y_windows, era5_windows, cloudsat_lat, cloudsat_lon, tile_coords, cloudsat_modis_filename_idx) in enumerate(dataloader_test):
                if isinstance(x_windows, list) and len(x_windows) == 0:
                    print(f'skip_{cloudsat_modis_filename_idx[0]}')
                    continue
                x_batch = x_windows[0]
                era5_batch = era5_windows[0]
                tile_coords = tile_coords[0]
                cloudsat_modis_filename_idx = cloudsat_modis_filename_idx[0]
                if torch.is_tensor(cloudsat_modis_filename_idx):
                    cloudsat_modis_filename_idx = cloudsat_modis_filename_idx.item()
                modis_date = str(cloudsat_modis_filename_idx).split('_')[3]
                yyyy, mm, dd, hh, minute = modis_date.split('.')
                seed = int(f'{mm}{dd}{hh}{minute}')
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                random.seed(seed)
                torch.backends.cudnn.deterministic = True
                shape = (len(x_batch), config.in_channels, config.image_size[0], config.image_size[1])
                # Draw the initial noise on the CPU so its sequence is independent of GPU count.
                cpu_gen = torch.Generator(device = 'cpu')
                cpu_gen.manual_seed(seed)
                sample_rand_all = torch.randn(shape, generator = cpu_gen, device = 'cpu')
                sample_rand_all = sample_rand_all.to(device)
                starts = tile_coords.detach().cpu().numpy().astype(int)
                num_windows = x_batch.shape[0]
                total_len = int(starts[-1] + 256)
                height_len = 80
                # Average overlapping copies of the CloudSat reference at each track position.
                y_batch = y_windows[0]
                y = np.full([4, total_len, height_len], np.nan, dtype = np.float32)
                fill_count_y = np.zeros((total_len, height_len), dtype = np.float32)
                for win_idx in range(num_windows):
                    s = starts[win_idx]
                    idxs = np.arange(s, s + 256, dtype = int)
                    y_split = y_batch[win_idx].detach().cpu().numpy()
                    y[:, idxs] = np.nansum(np.array([y_split, y[:, idxs]]), axis = 0)
                    fill_count_y[idxs] += 1
                y = y / np.maximum(fill_count_y, 1e-6)
                # Keep each window and its phase masks for column-wise selection.
                cand_outputs = []
                cand_mask_lwc = []
                cand_mask_iwc = []
                cand_starts = []
                for win0 in range(0, num_windows, window_bs):
                    win1 = min(win0 + window_bs, num_windows)
                    x_in = x_batch[win0:win1].to(device)
                    era5_in = era5_batch[win0:win1].to(device)
                    sample_rand = sample_rand_all[win0:win1]
                    output_split = gaussian_diffusion.ddim_sample(net, [x_in, era5_in], config.image_size, batch_size = x_in.shape[0], channels = config.in_channels, ddim_timesteps = 50, sample_rand = sample_rand)
                    output_split = output_split.detach().cpu().numpy()
                    for j in range(output_split.shape[0]):
                        local_out = output_split[j]
                        s = starts[win0 + j]
                        local_mask_lwc = np.nanmean((local_out[[0, 2]] > -0.95).astype(np.float32), axis = 0) >= local_cloud_vote_threshold
                        local_mask_iwc = np.nanmean((local_out[[1, 3]] > -0.95).astype(np.float32), axis = 0) >= local_cloud_vote_threshold
                        cand_outputs.append(local_out)
                        cand_mask_lwc.append(local_mask_lwc)
                        cand_mask_iwc.append(local_mask_iwc)
                        cand_starts.append(int(s))
                cand_outputs_phys = []
                for i in range(num_windows):
                    local_out_phys = revert_normalize_model_output(cloudsat_var_name_list, cand_outputs[i], cloudsat_var_mean_list, cloudsat_var_std_list, cloudsat_var_max_list, cloudsat_var_min_list, invalid_threshold = -0.95)
                    cand_outputs_phys.append(local_out_phys)
                cand_outputs_phys = np.stack(cand_outputs_phys, axis = 0)
                # Combine MODIS CWP values for positions shared by multiple windows.
                modis_cwp_collect = [[] for _ in range(total_len)]
                for i in range(num_windows):
                    s = cand_starts[i]
                    idxs = np.arange(s, s + 256, dtype = int)
                    modis_cwp_norm_local = x_batch[i, cwp_channel_index, :, cwp_center_index].detach().cpu().numpy()
                    for local_p, global_p in enumerate(idxs):
                        if 0 <= global_p < total_len:
                            modis_cwp_collect[global_p].append(modis_cwp_norm_local[local_p])
                modis_cwp_norm = np.full(total_len, -1.0, dtype = np.float32)
                for p in range(total_len):
                    if len(modis_cwp_collect[p]) > 0:
                        modis_cwp_norm[p] = np.nanmedian(np.asarray(modis_cwp_collect[p], dtype = np.float32))
                modis_cwp_g = revert_normalize_single(modis_cwp_norm, cwp_mean, cwp_std, cwp_max, cwp_min)
                output_mean = np.zeros([4, total_len, height_len], dtype = np.float32)
                mask_final_lwc = np.zeros((total_len, height_len), dtype = bool)
                mask_final_iwc = np.zeros((total_len, height_len), dtype = bool)
                selected_in_window = np.zeros((num_windows, cand_outputs_phys.shape[2]), dtype = bool)
                selected_count_list = []
                skip_no_candidate_count = 0
                skip_all_zero_cwp_count = 0
                # Rank the windows that cover each along-track position by predicted CWP.
                for p in range(total_len):
                    candidate_ids = []
                    candidate_local_ps = []
                    candidate_cwp_g = []
                    for i in range(num_windows):
                        s = cand_starts[i]
                        local_p = p - s
                        if local_p < 0 or local_p >= 256:
                            continue
                        valid_lwc_col = cand_mask_lwc[i][local_p, :].astype(np.float32)
                        valid_iwc_col = cand_mask_iwc[i][local_p, :].astype(np.float32)
                        cand_cwp = (np.maximum(cand_outputs_phys[i, 0, local_p, :], 0.0) * valid_lwc_col + np.maximum(cand_outputs_phys[i, 1, local_p, :], 0.0) * valid_iwc_col).sum() * 240.0 / 1000.0
                        candidate_ids.append(i)
                        candidate_local_ps.append(local_p)
                        candidate_cwp_g.append(cand_cwp)
                    if len(candidate_ids) == 0:
                        skip_no_candidate_count += 1
                        continue
                    candidate_ids = np.asarray(candidate_ids, dtype = int)
                    candidate_local_ps = np.asarray(candidate_local_ps, dtype = int)
                    candidate_cwp_g = np.asarray(candidate_cwp_g, dtype = np.float32)
                    finite = np.isfinite(candidate_cwp_g)
                    # For positive MODIS CWP, require a positive predicted column total.
                    if modis_cwp_g[p] > 0.0:
                        finite = finite & (candidate_cwp_g > 0.0)
                    if not np.any(finite):
                        skip_all_zero_cwp_count += 1
                        continue
                    candidate_ids = candidate_ids[finite]
                    candidate_local_ps = candidate_local_ps[finite]
                    candidate_cwp_g = candidate_cwp_g[finite]
                    top_k = min(cwp_select_top_k, len(candidate_ids))
                    order = np.argsort(-candidate_cwp_g)[:top_k]
                    selected_ids = candidate_ids[order]
                    selected_local_ps = candidate_local_ps[order]
                    selected_in_window[selected_ids, selected_local_ps] = True
                    selected_count_list.append(top_k)
                    selected_mask_lwc = np.stack([cand_mask_lwc[i][lp, :] for i, lp in zip(selected_ids, selected_local_ps)], axis = 0)
                    selected_mask_iwc = np.stack([cand_mask_iwc[i][lp, :] for i, lp in zip(selected_ids, selected_local_ps)], axis = 0)
                    mask_final_lwc[p, :] = np.mean(selected_mask_lwc.astype(np.float32), axis = 0) >= base_cloud_vote_threshold
                    mask_final_iwc[p, :] = np.mean(selected_mask_iwc.astype(np.float32), axis = 0) >= base_cloud_vote_threshold
                    # Average each phase only over selected members that contain it at that level.
                    valid_lwc = selected_mask_lwc.astype(np.float32)
                    for c in [0, 2]:
                        vals = np.stack([cand_outputs_phys[i, c, lp, :] for i, lp in zip(selected_ids, selected_local_ps)], axis = 0)
                        sum_vals = np.sum(np.where(valid_lwc > 0.5, vals, 0.0), axis = 0)
                        cnt_vals = np.sum(valid_lwc > 0.5, axis = 0)
                        output_mean[c, p, :] = np.divide(sum_vals, cnt_vals, out = np.zeros(height_len, dtype = np.float32), where = cnt_vals > 0)
                    valid_iwc = selected_mask_iwc.astype(np.float32)
                    for c in [1, 3]:
                        vals = np.stack([cand_outputs_phys[i, c, lp, :] for i, lp in zip(selected_ids, selected_local_ps)], axis = 0)
                        sum_vals = np.sum(np.where(valid_iwc > 0.5, vals, 0.0), axis = 0)
                        cnt_vals = np.sum(valid_iwc > 0.5, axis = 0)
                        output_mean[c, p, :] = np.divide(sum_vals, cnt_vals, out = np.zeros(height_len, dtype = np.float32), where = cnt_vals > 0)
                output_mean[0, ~mask_final_lwc] = 0.0
                output_mean[2, ~mask_final_lwc] = 0.0
                output_mean[1, ~mask_final_iwc] = 0.0
                output_mean[3, ~mask_final_iwc] = 0.0
                output_mean[~np.isfinite(output_mean)] = 0.0
                if len(selected_count_list) > 0:
                    print('CWP-max-selected ensemble 2d/cases: top_k={0}, mean_selected={1:.2f}, total_col={2}, skip_no_candidate={3}, skip_all_zero_cwp={4}, seed={5}'\
                          .format(cwp_select_top_k, float(np.mean(selected_count_list)), total_len, skip_no_candidate_count, skip_all_zero_cwp_count, seed))
                output_sample_norm = _select_representative_profile(cand_outputs = cand_outputs, cand_mask_lwc = cand_mask_lwc, cand_mask_iwc = cand_mask_iwc, \
                                                                    cand_starts = cand_starts, mask_target_lwc = mask_final_lwc, mask_target_iwc = mask_final_iwc, \
                                                                    total_len = total_len, height_len = height_len, profile_stride = profile_stride, transition_band = transition_band)
                # Use the representative realization's own phase masks after selection.
                pair_invalid_lwc = ((~np.isfinite(output_sample_norm[0])) | (~np.isfinite(output_sample_norm[2])) | (output_sample_norm[0] <= -0.95) | (output_sample_norm[2] <= -0.95))
                pair_invalid_iwc = ((~np.isfinite(output_sample_norm[1])) | (~np.isfinite(output_sample_norm[3])) | (output_sample_norm[1] <= -0.95) | (output_sample_norm[3] <= -0.95))
                output_sample_norm[0, pair_invalid_lwc] = -1.0
                output_sample_norm[2, pair_invalid_lwc] = -1.0
                output_sample_norm[1, pair_invalid_iwc] = -1.0
                output_sample_norm[3, pair_invalid_iwc] = -1.0
                output_sample_norm[~np.isfinite(output_sample_norm)] = -1.0
                output_sample_norm[output_sample_norm < -0.95] = -1.0
                output_sample = revert_normalize_model_output(cloudsat_var_name_list, output_sample_norm, cloudsat_var_mean_list, cloudsat_var_std_list, cloudsat_var_max_list, cloudsat_var_min_list, invalid_threshold = -0.95)
                output_sample[~np.isfinite(output_sample)] = 0.0
                y = revert_normalize(cloudsat_var_name_list, y, cloudsat_var_mean_list, cloudsat_var_std_list, cloudsat_var_max_list, cloudsat_var_min_list)
                cloudsat_lat = cloudsat_lat[0].detach().cpu().numpy()
                cloudsat_lon = cloudsat_lon[0].detach().cpu().numpy()
                y = y.astype(np.float32)
                output_mean = output_mean.astype(np.float32)
                output_sample = output_sample.astype(np.float32)
                cloudsat_lat = cloudsat_lat.astype(np.float32)
                cloudsat_lon = cloudsat_lon.astype(np.float32)
                idx_str = str(cloudsat_modis_filename_idx)
                _save_profile_nc(y, cloudsat_lat, cloudsat_lon, output_loc + f'/y_{idx_str}.nc')
                _save_profile_nc(output_mean, cloudsat_lat, cloudsat_lon, output_loc + f'/output_{idx_str}.nc')
                _save_profile_nc(output_sample, cloudsat_lat, cloudsat_lon, output_loc + f'/output_sample_{idx_str}.nc')
                _save_ensemble_nc(cand_outputs_phys, cand_starts, cand_mask_lwc, cand_mask_iwc, selected_in_window, cloudsat_lat, cloudsat_lon, output_loc + f'/output_ensemble_{idx_str}.nc')
    elif mode == '3d':
        with torch.no_grad():
            for batch, (x_windows, y_windows, era5_windows, cloudsat_lat, cloudsat_lon, tile_coords, cloudsat_modis_filename_idx) in enumerate(dataloader_test):
                if isinstance(x_windows, list) and len(x_windows) == 0:
                    print(f'skip_{cloudsat_modis_filename_idx[0]}')
                    continue
                x_batch = x_windows[0] # (num_samples, C_x, 256, 128)
                era5_batch = era5_windows[0] # (num_samples, C_e, 256, 80)
                cloudsat_modis_filename_idx = cloudsat_modis_filename_idx[0]
                if torch.is_tensor(cloudsat_modis_filename_idx):
                    cloudsat_modis_filename_idx = cloudsat_modis_filename_idx.item()
                try:
                    cloudsat_modis_filename_idx = int(cloudsat_modis_filename_idx)
                except Exception:
                    pass
                num_samples = x_batch.shape[0]
                total_len = x_batch.shape[2]
                height_len = 80
                # Reuse the case seed across shifts while drawing distinct noise for each member.
                cases_date = cases_dic['date']
                modis_date = cases_date.split('_')[3]
                yyyy, mm, dd, hh, minute = modis_date.split('.')
                seed = int(f'{mm}{dd}{hh}{minute}')
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                random.seed(seed)
                torch.backends.cudnn.deterministic = True
                shape = (len(x_batch), config.in_channels, config.image_size[0], config.image_size[1])
                cpu_gen = torch.Generator(device = 'cpu')
                cpu_gen.manual_seed(seed)
                sample_rand_all = torch.randn(shape, generator = cpu_gen, device = 'cpu')
                sample_rand_all = sample_rand_all.to(device)
                cand_outputs = []
                cand_mask_lwc = []
                cand_mask_iwc = []
                for samp0 in range(0, num_samples, window_bs):
                    samp1 = min(samp0 + window_bs, num_samples)
                    x_in = x_batch[samp0:samp1].to(device)
                    era5_in = era5_batch[samp0:samp1].to(device)
                    sample_rand = sample_rand_all[samp0:samp1]
                    output_split = gaussian_diffusion.ddim_sample(net, [x_in, era5_in], config.image_size, batch_size = x_in.shape[0], channels = config.in_channels, ddim_timesteps = 50, sample_rand = sample_rand)
                    output_split = output_split.detach().cpu().numpy()
                    for j in range(output_split.shape[0]):
                        local_out = output_split[j]
                        local_mask_lwc = np.nanmean((local_out[[0, 2]] > -0.95).astype(np.float32), axis = 0) >= local_cloud_vote_threshold
                        local_mask_iwc = np.nanmean((local_out[[1, 3]] > -0.95).astype(np.float32), axis = 0) >= local_cloud_vote_threshold
                        cand_outputs.append(local_out)
                        cand_mask_lwc.append(local_mask_lwc)
                        cand_mask_iwc.append(local_mask_iwc)
                cand_outputs = np.stack(cand_outputs, axis = 0)
                cand_mask_lwc = np.stack(cand_mask_lwc, axis = 0)
                cand_mask_iwc = np.stack(cand_mask_iwc, axis = 0)
                cand_outputs_phys = np.zeros_like(cand_outputs, dtype = np.float32)
                for si in range(cand_outputs.shape[0]):
                    cand_outputs_phys[si] = revert_normalize_model_output(cloudsat_var_name_list, cand_outputs[si], cloudsat_var_mean_list, cloudsat_var_std_list, cloudsat_var_max_list, cloudsat_var_min_list, invalid_threshold = -0.95)
                # Select ensemble members independently for each column of the shifted strip.
                modis_cwp_norm_all = x_batch[:, cwp_channel_index, :, cwp_center_index].detach().cpu().numpy()
                modis_cwp_norm = np.nanmedian(modis_cwp_norm_all, axis = 0)
                modis_cwp_g = revert_normalize_single(modis_cwp_norm, cwp_mean, cwp_std, cwp_max, cwp_min)
                sample_cwp_g = (np.maximum(cand_outputs_phys[:, 0], 0.0) * cand_mask_lwc.astype(np.float32) + np.maximum(cand_outputs_phys[:, 1], 0.0) * cand_mask_iwc.astype(np.float32)).sum(axis = -1) * 240.0 / 1000.0
                output = np.zeros((4, total_len, height_len), dtype = np.float32)
                mask_final_lwc = np.zeros((total_len, height_len), dtype = bool)
                mask_final_iwc = np.zeros((total_len, height_len), dtype = bool)
                selected_count_list = []
                for p in range(total_len):
                    # For positive MODIS CWP, require a positive predicted column total.
                    sample_cwp_p = sample_cwp_g[:, p]
                    finite = np.isfinite(sample_cwp_p)
                    if modis_cwp_g[p] > 0.0:
                        finite = finite & (sample_cwp_p > 0.0)
                    if not np.any(finite):
                        continue
                    valid_sample_ids = np.where(finite)[0]
                    sample_cwp_valid = sample_cwp_p[finite]
                    top_k = min(cwp_select_top_k, len(valid_sample_ids))
                    selected_ids = valid_sample_ids[np.argsort(-sample_cwp_valid)[:top_k]]
                    selected_count_list.append(top_k)
                    selected_mask_lwc = cand_mask_lwc[selected_ids, p, :]
                    selected_mask_iwc = cand_mask_iwc[selected_ids, p, :]
                    mask_final_lwc[p, :] = np.mean(selected_mask_lwc.astype(np.float32), axis = 0) >= base_cloud_vote_threshold
                    mask_final_iwc[p, :] = np.mean(selected_mask_iwc.astype(np.float32), axis = 0) >= base_cloud_vote_threshold
                    # Use phase-specific means within the selected subset.
                    valid_lwc = selected_mask_lwc.astype(np.float32)
                    for c in [0, 2]:
                        vals = cand_outputs_phys[selected_ids, c, p, :]
                        sum_vals = np.sum(np.where(valid_lwc > 0.5, vals, 0.0), axis = 0)
                        cnt_vals = np.sum(valid_lwc > 0.5, axis = 0)
                        output[c, p, :] = np.divide(sum_vals, cnt_vals, out = np.zeros(height_len, dtype = np.float32), where = cnt_vals > 0)
                    valid_iwc = selected_mask_iwc.astype(np.float32)
                    for c in [1, 3]:
                        vals = cand_outputs_phys[selected_ids, c, p, :]
                        sum_vals = np.sum(np.where(valid_iwc > 0.5, vals, 0.0), axis = 0)
                        cnt_vals = np.sum(valid_iwc > 0.5, axis = 0)
                        output[c, p, :] = np.divide(sum_vals, cnt_vals, out = np.zeros(height_len, dtype = np.float32), where = cnt_vals > 0)
                if len(selected_count_list) > 0:
                    print('CWP-max-selected ensemble 3d profile_{0}: top_k={1}, mean_selected={2:.2f}, total_col={3}, seed={4}'.format(cloudsat_modis_filename_idx, cwp_select_top_k, float(np.mean(selected_count_list)), total_len, seed))
                output[0, ~mask_final_lwc] = 0.0
                output[2, ~mask_final_lwc] = 0.0
                output[1, ~mask_final_iwc] = 0.0
                output[3, ~mask_final_iwc] = 0.0
                output[~np.isfinite(output)] = 0.0
                cloudsat_lat = cloudsat_lat[0].detach().cpu().numpy()
                cloudsat_lon = cloudsat_lon[0].detach().cpu().numpy()
                output = output.astype(np.float32)
                cloudsat_lat = cloudsat_lat.astype(np.float32)
                cloudsat_lon = cloudsat_lon.astype(np.float32)
                output = xr.Dataset({
                    'lwc':(('point', 'cloudsat_height'), output[0]), 'iwc':(('point', 'cloudsat_height'), output[1]), 'ler':(('point', 'cloudsat_height'), output[2]), 'ier':(('point', 'cloudsat_height'), output[3]), \
                    'cloudsat_lat':('point', cloudsat_lat), 'cloudsat_lon':('point', cloudsat_lon), \
                }, coords = {'point':np.arange(output.shape[1]), 'cloudsat_height':np.arange(output.shape[2])})
                output.to_netcdf(output_loc + f'/output_{cloudsat_modis_filename_idx}.nc')

def test_concat(save_loc, cases_dic, center_lat):
    def _nearest_interpolate(source_xy, source_vals, x_coord, y_coord, max_dist_km = 1.0):
        """
        Assign the nearest source profile to
        each grid column within max_dist_km.

        Source coordinates are (x, y) pairs in kilometers. Each profile
        contains LWC, IWC, LER, and IER at all levels. Return the
        gridded fields, a coverage mask, and nearest-neighbor
        distances. Unsupported columns remain NaN.
        """
        source_xy = np.asarray(source_xy, dtype = np.float64)
        source_vals = np.asarray(source_vals, dtype = np.float32)
        patch_x = len(x_coord)
        patch_y = len(y_coord)
        nchannel = source_vals.shape[1]
        nheight = source_vals.shape[2]
        X, Y = np.meshgrid(x_coord.astype(np.float64), y_coord.astype(np.float64), indexing = 'ij')
        target_xy = np.column_stack([X.ravel(), Y.ravel()])
        tree = cKDTree(source_xy)
        dist, nn = tree.query(target_xy, k = 1)
        valid_target = dist <= max_dist_km
        print(f'KDTree nearest interpolation: source points={source_xy.shape[0]}, target points={target_xy.shape[0]}, coverage={np.mean(valid_target):.3f}, max_dist={np.nanmax(dist[valid_target]):.3f} km')
        output_flat = np.full((target_xy.shape[0], nchannel, nheight), np.nan, dtype = np.float32)
        output_flat[valid_target] = source_vals[nn[valid_target]]
        output_3d = output_flat.reshape(patch_x, patch_y, nchannel, nheight).transpose(2, 0, 1, 3)
        support_2d = valid_target.reshape(patch_x, patch_y)
        nearest_dist = dist.reshape(patch_x, patch_y).astype(np.float32)
        nearest_dist[~support_2d] = np.nan
        return output_3d, support_2d, nearest_dist
    cases_name = cases_dic['name']
    cases_date = cases_dic['date']
    output_loc = save_loc + f'/Concat/{cases_name}/Lat_{center_lat:.2f}'
    os.makedirs(output_loc, exist_ok = True)
    part_loc = save_loc + f'/Slice/{cases_name}/Lat_{center_lat:.2f}'
    output_profile_path_list = sorted(glob.glob(part_loc + '/output_*.nc'))
    if len(output_profile_path_list) == 0:
        raise FileNotFoundError(f'No 3D part files found in {part_loc}')
    patch_size = 200
    res_km = 1.0
    nheight = 80
    height_coord = np.arange(nheight, dtype = np.float32) * 0.24
    # A zero smoothing width preserves the nearest-neighbor values.
    sigma = (0, 0)
    use_type_mask_constraint = False
    def _parse_shift(path):
        name = os.path.basename(path)
        name = name.replace('output_', '').replace('.nc', '')
        try:
            return int(name)
        except Exception:
            return 0
    def _get_profile_lat_lon(ds):
        if ('profile_lat' in ds) and ('profile_lon' in ds):
            lat = np.asarray(ds['profile_lat'].values, dtype = np.float64)
            lon = np.asarray(ds['profile_lon'].values, dtype = np.float64)
        else:
            lat = np.asarray(ds['cloudsat_lat'].values, dtype = np.float64)
            lon = np.asarray(ds['cloudsat_lon'].values, dtype = np.float64)
        return lat, lon
    def _lon_diff(lon, lon0):
        return ((lon - lon0 + 180.0) % 360.0) - 180.0
    def _to_local_en(lat, lon, lat0, lon0):
        lat = np.asarray(lat, dtype = np.float64)
        lon = np.asarray(lon, dtype = np.float64)
        east = _lon_diff(lon, lon0) * 111.32 * np.cos(np.deg2rad(lat0))
        north = (lat - lat0) * 111.32
        return east, north
    # Use the slice closest to zero shift as the reference track.
    shifts = np.array([_parse_shift(p) for p in output_profile_path_list], dtype = int)
    sort_idx = np.argsort(shifts)
    output_profile_path_list = [output_profile_path_list[i] for i in sort_idx]
    shifts = shifts[sort_idx]
    ref_idx = int(np.argmin(np.abs(shifts)))
    ref_path = output_profile_path_list[ref_idx]
    with xr.open_dataset(ref_path) as ref_ds:
        ref_lat, ref_lon = _get_profile_lat_lon(ref_ds)
    if ref_lat.size < 2:
        raise ValueError(f'Reference profile too short: {ref_path}')
    center_idx = int(np.nanargmin(np.abs(ref_lat - center_lat)))
    center_lat0 = float(ref_lat[center_idx])
    center_lon0 = float(ref_lon[center_idx])
    # Estimate the local along-track direction near the requested latitude.
    i0 = max(center_idx - 50, 0)
    i1 = min(center_idx + 50, ref_lat.size - 1)
    if i1 <= i0:
        i0 = 0
        i1 = ref_lat.size - 1
    east0, north0 = _to_local_en(ref_lat[i0], ref_lon[i0], center_lat0, center_lon0)
    east1, north1 = _to_local_en(ref_lat[i1], ref_lon[i1], center_lat0, center_lon0)
    t = np.array([east1 - east0, north1 - north0], dtype = np.float64)
    t_norm = np.hypot(t[0], t[1])
    if t_norm < 1e-6:
        t = np.array([0.0, 1.0], dtype = np.float64)
        t_norm = 1.0
    t = t / t_norm
    n = np.array([t[1], -t[0]], dtype = np.float64)
    # Orient the cross-track axis toward positive swath shifts.
    positive_shift_idx = np.where(shifts > 0)[0]
    if positive_shift_idx.size > 0:
        pos_path = output_profile_path_list[positive_shift_idx[np.argmin(shifts[positive_shift_idx])]]
        with xr.open_dataset(pos_path) as pos_ds:
            pos_lat, pos_lon = _get_profile_lat_lon(pos_ds)
        if pos_lat.size > center_idx:
            pe, pn = _to_local_en(pos_lat[center_idx], pos_lon[center_idx], center_lat0, center_lon0)
            pos_x = pe * n[0] + pn * n[1]
            if pos_x < 0:
                n = -n
    half = patch_size // 2
    x_coord = (np.arange(patch_size, dtype = np.float32) - half) * res_km
    y_coord = (np.arange(patch_size, dtype = np.float32) - half) * res_km
    source_xy_list = []
    source_vals_list = []
    max_interp_dist_km = 1.0
    for output_2d_path in tqdm(output_profile_path_list, disable = True):
        with xr.open_dataset(output_2d_path) as part_ds:
            lat, lon = _get_profile_lat_lon(part_ds)
            lwc = np.asarray(part_ds['lwc'].values, dtype = np.float32)
            iwc = np.asarray(part_ds['iwc'].values, dtype = np.float32)
            ler = np.asarray(part_ds['ler'].values, dtype = np.float32)
            ier = np.asarray(part_ds['ier'].values, dtype = np.float32)
        east, north = _to_local_en(lat, lon, center_lat0, center_lon0)
        x_km = east * n[0] + north * n[1]
        y_km = east * t[0] + north * t[1]
        valid_point = (np.isfinite(x_km) & np.isfinite(y_km) & (x_km >= x_coord[0] - max_interp_dist_km) & (x_km <= x_coord[-1] + max_interp_dist_km) & (y_km >= y_coord[0] - max_interp_dist_km) & (y_km <= y_coord[-1] + max_interp_dist_km))
        if not np.any(valid_point):
            continue
        source_xy_this = np.column_stack([x_km[valid_point], y_km[valid_point]]).astype(np.float64)
        source_vals_this = np.stack([lwc[valid_point], iwc[valid_point], ler[valid_point], ier[valid_point]], axis = 1).astype(np.float32)
        source_vals_this[~np.isfinite(source_vals_this)] = 0.0
        source_xy_list.append(source_xy_this)
        source_vals_list.append(source_vals_this)
    if len(source_xy_list) == 0:
        raise ValueError('No valid source points found for test_concat.')
    source_xy = np.concatenate(source_xy_list, axis = 0)
    source_vals = np.concatenate(source_vals_list, axis = 0)
    valid_source = (np.isfinite(source_xy[:, 0]) & np.isfinite(source_xy[:, 1]))
    source_xy = source_xy[valid_source]
    source_vals = source_vals[valid_source]
    if source_xy.shape[0] == 0:
        raise ValueError('No finite source points found for KDTree interpolation.')
    output_3d, support_2d, nearest_dist = _nearest_interpolate(source_xy = source_xy, source_vals = source_vals, x_coord = x_coord, y_coord = y_coord, max_dist_km = max_interp_dist_km)
    coverage = np.mean(support_2d)
    if coverage < 1:
        raise ValueError(f'KDTree support coverage is low: {coverage:.3f}.')
    water_mask_2d_before = support_2d & np.any(output_3d[[0, 2]] > 0, axis = (0, 3))
    ice_mask_2d_before = support_2d & np.any(output_3d[[1, 3]] > 0, axis = (0, 3))
    smoothed_output = np.full_like(output_3d, np.nan, dtype = np.float32)
    for c in range(4):
        if use_type_mask_constraint:
            if c in [0, 2]:
                type_mask_2d = water_mask_2d_before
            else:
                type_mask_2d = ice_mask_2d_before
        else:
            type_mask_2d = support_2d
        for h in range(nheight):
            layer = output_3d[c, :, :, h].copy()
            if use_type_mask_constraint:
                layer_for_smooth = layer.copy()
                layer_for_smooth[~type_mask_2d] = np.nan
            else:
                layer_for_smooth = layer.copy()
                layer_for_smooth[~support_2d] = np.nan
            if sigma == (0, 0):
                out = layer_for_smooth
            else:
                mask = np.isfinite(layer_for_smooth).astype(np.float32)
                layer0 = np.nan_to_num(layer_for_smooth, nan = 0.0).astype(np.float32)
                layer_smooth = gaussian_filter(layer0, sigma = sigma, mode = 'nearest')
                mask_smooth = gaussian_filter(mask, sigma = sigma, mode = 'nearest')
                out = np.full((patch_size, patch_size), np.nan, dtype = np.float32)
                good = mask_smooth > 1e-6
                out[good] = layer_smooth[good] / mask_smooth[good]
            out[~support_2d] = np.nan
            if use_type_mask_constraint:
                out[support_2d & (~type_mask_2d)] = 0.0
            smoothed_output[c, :, :, h] = out
    smoothed_output = smoothed_output.astype(np.float32)
    # Convert the local grid back to geographic coordinates for plotting and SHDOM.
    X, Y = np.meshgrid(x_coord.astype(np.float64), y_coord.astype(np.float64), indexing = 'ij')
    east_grid = X * n[0] + Y * t[0]
    north_grid = X * n[1] + Y * t[1]
    lat_grid = center_lat0 + north_grid / 111.32
    lon_grid = center_lon0 + east_grid / (111.32 * np.cos(np.deg2rad(center_lat0)))
    lon_grid = np.mod(lon_grid, 360.0)
    domain_ds = xr.Dataset({'lwc': (('x_km', 'y_km', 'height'), smoothed_output[0]), 'iwc': (('x_km', 'y_km', 'height'), smoothed_output[1]), \
                            'ler': (('x_km', 'y_km', 'height'), smoothed_output[2]), 'ier': (('x_km', 'y_km', 'height'), smoothed_output[3]), \
                            'lat': (('x_km', 'y_km'), lat_grid.astype(np.float32)), 'lon': (('x_km', 'y_km'), lon_grid.astype(np.float32)), \
                            'nearest_dist': (('x_km', 'y_km'), nearest_dist.astype(np.float32)), \
                            }, coords = {'x_km': x_coord.astype(np.float32), 'y_km': y_coord.astype(np.float32), 'height': height_coord.astype(np.float32)})
    domain_ds.attrs['date'] = cases_date
    domain_ds.attrs['center_lat'] = float(center_lat0)
    domain_ds.attrs['center_lon'] = float(center_lon0)
    domain_ds.attrs['along_track_east'] = float(t[0])
    domain_ds.attrs['along_track_north'] = float(t[1])
    domain_ds.attrs['cross_track_east'] = float(n[0])
    domain_ds.attrs['cross_track_north'] = float(n[1])
    domain_ds.attrs['description'] = '3D cloud field assembled from MODIS swath cross-track shifts.'
    domain_ds.to_netcdf(output_loc + '/domain.nc')
    print(domain_ds)