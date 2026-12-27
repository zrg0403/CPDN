"""
Define the Cloud Property Diffusion Network (CPDN).

The horizontal encoder extracts features at four cross-track scales and
projects them onto the vertical grid. The denoising U-Net combines noisy
cloud profiles with ERA5 profiles. Feature-wise linear modulation (FiLM)
injects the MODIS features into the residual blocks.

The default model expects 27 input channels from the MODIS strip, three
ERA5 variables, and four cloud variables. The channel order follows
M1_Data.py and must match the checkpoint loaded by M3_Train.py.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class HorizontalConditionEncoder(nn.Module):
    def __init__(self,
                 in_ch:int = 23,           # 15 radiances and 8 additional MODIS fields
                 proj_ch:int = 64,
                 target_height:int = 80,
                 width:int = 128,
                 scales = (0, 1, 2, 3),    # Cross-track widths W, W/2, W/4, and W/8
                 base_ch:int = 64,
                 pos_dim:int = 4           # Sine and cosine of latitude and longitude
                 ):
        super().__init__()
        self.in_ch = in_ch
        self.proj_ch = proj_ch
        self.target_height = target_height
        self.width = width
        self.scales = tuple(scales)
        self.base_ch = base_ch
        self.conv0 = nn.Sequential(
            nn.Conv2d(in_ch + pos_dim, base_ch, kernel_size = 3, padding = 1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch, kernel_size = 3, padding = 1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, proj_ch, kernel_size = 1),
            nn.GroupNorm(8, proj_ch),
            nn.SiLU()
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(proj_ch, proj_ch, kernel_size = 3, padding = 1),
            nn.GroupNorm(8, proj_ch),
            nn.SiLU(),
            nn.AvgPool2d(kernel_size = (1, 2), stride = (1, 2))
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(proj_ch, proj_ch, kernel_size = 3, padding = 1),
            nn.GroupNorm(8, proj_ch),
            nn.SiLU(),
            nn.AvgPool2d(kernel_size = (1, 2), stride = (1, 2))
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(proj_ch, proj_ch, kernel_size = 3, padding = 1),
            nn.GroupNorm(8, proj_ch),
            nn.SiLU(),
            nn.AvgPool2d(kernel_size = (1, 2), stride = (1, 2))
        )
        # Learn a separate width-to-height projection for each channel at each scale.
        self.proj_weights = nn.ParameterDict()
        for s in self.scales:
            w_i = self._width_at_scale(s)
            name = f'proj_w_s{s}'
            self.proj_weights[name] = nn.Parameter(torch.randn(self.proj_ch, w_i, self.target_height) * (1.0 / (w_i ** 0.5)))
        self.post_convs = nn.ModuleDict()
        for s in self.scales:
            self.post_convs[f'p{s}'] = nn.Sequential(
                nn.Conv2d(self.proj_ch, self.proj_ch, kernel_size = 3, padding = 1),
                nn.GroupNorm(8, self.proj_ch),
                nn.SiLU(),
                nn.Conv2d(self.proj_ch, self.proj_ch, kernel_size = 3, padding = 1),
                nn.GroupNorm(8, self.proj_ch),
                nn.SiLU()
            )
    def _width_at_scale(self, s:int):
        return max(1, self.width // (2 ** s))
    def forward(self, x:torch.Tensor):
        """
        Project MODIS features onto the vertical profile grid.

        Map an input of shape (B, in_ch + pos_dim, P, W) to one tensor of shape
        (B, proj_ch, P, H) per scale. P counts along-track positions, W is the
        strip width, and H counts vertical levels.
        """
        feat_s0 = self.conv0(x)
        feat_s1 = self.conv1(feat_s0)
        feat_s2 = self.conv2(feat_s1)
        feat_s3 = self.conv3(feat_s2)
        feat_map = {0:feat_s0, 1:feat_s1, 2:feat_s2, 3:feat_s3}
        cond_pyramid = []
        for s in self.scales:
            feat = feat_map[s]
            _, c_feat, p_feat, w_feat = feat.shape
            assert c_feat == self.proj_ch, f"feat channels ({c_feat}) != proj_ch ({self.proj_ch})"
            name = f'proj_w_s{s}'
            proj_w = self.proj_weights[name]
            w_i = proj_w.shape[1]
            assert w_i == w_feat, f"scale {s} width mismatch: feat W={w_feat}, proj_w W={w_i}"
            # Contract the width dimension while preserving along-track positions.
            out = torch.einsum('bcpw,cwh->bcph', feat, proj_w)
            out = self.post_convs[f'p{s}'](out)
            cond_pyramid.append(out)
        return cond_pyramid

# Sinusoidal embedding of the diffusion time step.
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t: torch.Tensor):
        device = t.device
        half = self.dim // 2
        emb = torch.exp(-math.log(10000) * torch.arange(0, half, device = device) / half)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim = -1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb

class ResConvBlockFiLM(nn.Module):
    """
    Modulate a residual block with time and MODIS features.

    Add the projected time embedding after the first normalization. After the
    second normalization, apply a scale of 1 + gamma and an offset of beta from
    the conditioning features. Add the shortcut after activation.
    """
    def __init__(self, in_ch, out_ch, time_emb_dim = None, cond_ch = 0):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.time_emb_dim = time_emb_dim
        self.cond_ch = cond_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size = 3, padding = 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size = 3, padding = 1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_ch)
            )
        else:
            self.time_mlp = None
        self.film_proj = nn.Conv2d(cond_ch, out_ch * 2, kernel_size = 1)
        nn.init.normal_(self.film_proj.weight, mean = 0.0, std = 1e-3)
        nn.init.zeros_(self.film_proj.bias)
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size = 1)
        else:
            self.shortcut = nn.Identity()
    def forward(self, x, t_emb = None, cond = None):
        """
        Apply an optional time embedding and a spatially aligned condition.

        The condition has shape (B, cond_ch, P, H).
        The output has shape (B, out_ch, P, H).
        """
        h = self.conv1(x)
        h = self.norm1(h)
        if self.time_mlp is not None and t_emb is not None:
            t_add = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
            h = h + t_add
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h)
        film = self.film_proj(cond)
        gamma, beta = torch.split(film, self.out_ch, dim = 1)
        h = h * (1.0 + gamma) + beta
        h = self.act(h)
        return h + self.shortcut(x)

class DownFiLM(nn.Module):
    """
    Apply two residual blocks and retain their output for a skip connection.

    Average pooling halves both the along-track and vertical dimensions.
    """
    def __init__(self, in_ch, out_ch, time_emb_dim = None, cond_ch = 0):
        super().__init__()
        self.block_1 = ResConvBlockFiLM(in_ch, out_ch, time_emb_dim, cond_ch)
        self.block_2 = ResConvBlockFiLM(out_ch, out_ch, time_emb_dim, cond_ch)
        self.pool = nn.AvgPool2d(kernel_size = 2, stride = 2)
    def forward(self, x, t_emb = None, cond = None):
        skip = self.block_1(x, t_emb = t_emb, cond = cond)
        skip = self.block_2(skip, t_emb = t_emb, cond = cond)
        x_down = self.pool(skip)
        return skip, x_down

class UpFiLM(nn.Module):
    """
    Upsample both spatial dimensions and
    concatenate the matching skip features.

    Two conditioned residual blocks fuse the features at the finer resolution.
    """
    def __init__(self, in_ch, out_ch, time_emb_dim = None, cond_ch = 0):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size = 2, stride = 2)
        self.block_1 = ResConvBlockFiLM(out_ch * 2, out_ch, time_emb_dim, cond_ch)
        self.block_2 = ResConvBlockFiLM(out_ch, out_ch, time_emb_dim, cond_ch)
    def forward(self, x, skip, t_emb = None, cond = None):
        x = self.upconv(x)
        x = torch.cat([x, skip], dim = 1)
        x = self.block_1(x, t_emb = t_emb, cond = cond)
        x = self.block_2(x, t_emb = t_emb, cond = cond)
        return x

def resize_cond_to(cond, target_spatial):
    """
    Resize a conditioning map to (P, H) by bilinear interpolation.

    Return None if the input is None.
    """
    if cond is None:
        return None
    tp, th = target_spatial
    _, _, p_cond, h_cond = cond.shape
    if (p_cond == tp) and (h_cond == th):
        return cond
    cond_resized = F.interpolate(cond, size = (tp, th), mode = 'bilinear', align_corners = False)
    return cond_resized

class VerticalDenoisingModule(nn.Module):
    """
    Predict the noise in a vertical cross section of cloud properties.

    The denoiser concatenates ERA5 profiles with the noisy cloud variables.
    Four MODIS feature maps condition the input block, encoder, bottleneck, and
    decoder at their respective resolutions.
    """
    def __init__(self, in_ch = 4, cond_ch = 64, base_ch = 64, time_emb_dim = 128):
        """
        Set the channel counts and the size of the time embedding.

        The input block also receives three ERA5 channels.
        """
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )
        # Concatenate the four noisy cloud variables with three ERA5 profiles.
        self.inc = ResConvBlockFiLM(in_ch + 3, base_ch, time_emb_dim, cond_ch = cond_ch)
        self.down1 = DownFiLM(base_ch, base_ch * 2, time_emb_dim, cond_ch = cond_ch)
        self.down2 = DownFiLM(base_ch * 2, base_ch * 4, time_emb_dim, cond_ch = cond_ch)
        self.down3 = DownFiLM(base_ch * 4, base_ch* 8, time_emb_dim, cond_ch = cond_ch)
        self.bot = ResConvBlockFiLM(base_ch * 8, base_ch * 16, time_emb_dim, cond_ch = cond_ch)
        self.up3 = UpFiLM(base_ch * 16, base_ch * 8, time_emb_dim, cond_ch = cond_ch)
        self.up2 = UpFiLM(base_ch * 8, base_ch * 4, time_emb_dim, cond_ch = cond_ch)
        self.up1 = UpFiLM(base_ch * 4, base_ch * 2, time_emb_dim, cond_ch = cond_ch)
        self.out_conv = nn.Conv2d(base_ch * 2, in_ch, kernel_size = 1)
    def forward(self, noisy_y, cond_pyramid, t, era5):
        """
        Predict noise with the same shape as noisy_y, (B, in_ch, P, H).

        Resize each of the four conditioning maps to match its block. The time
        step tensor t has one entry per sample.
        """
        t_emb = self.time_mlp(t)
        cond0 = cond_pyramid[0]
        cond1 = cond_pyramid[1]
        cond2 = cond_pyramid[2]
        cond3 = cond_pyramid[3]
        noisy_y = torch.cat([noisy_y, era5], dim = 1)
        cond0_r = resize_cond_to(cond0, (noisy_y.shape[2], noisy_y.shape[3]))
        x1 = self.inc(noisy_y, t_emb = t_emb, cond = cond0_r)
        cond1_r = resize_cond_to(cond1, (x1.shape[2], x1.shape[3]))
        skip1, x2 = self.down1(x1, t_emb = t_emb, cond = cond1_r)
        cond2_r = resize_cond_to(cond2, (x2.shape[2], x2.shape[3]))
        skip2, x3 = self.down2(x2, t_emb = t_emb, cond = cond2_r)
        cond3_r = resize_cond_to(cond3, (x3.shape[2], x3.shape[3]))
        skip3, x4 = self.down3(x3, t_emb = t_emb, cond = cond3_r)
        cond3_bot = resize_cond_to(cond3, (x4.shape[2], x4.shape[3]))
        x_bot = self.bot(x4, t_emb = t_emb, cond = cond3_bot)
        cond3_up = resize_cond_to(cond3, (skip3.shape[2], skip3.shape[3]))
        u3 = self.up3(x_bot, skip3, t_emb = t_emb, cond = cond3_up)
        cond2_up = resize_cond_to(cond2, (skip2.shape[2], skip2.shape[3]))
        u2 = self.up2(u3, skip2, t_emb = t_emb, cond = cond2_up)
        cond1_up = resize_cond_to(cond1, (skip1.shape[2], skip1.shape[3]))
        u1 = self.up1(u2, skip1, t_emb = t_emb, cond = cond1_up)
        out = self.out_conv(u1)
        return out

class CondDiffusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = HorizontalConditionEncoder()
        self.diffusion = VerticalDenoisingModule()
    def forward(self, noisy_y, t, x):
        cond = self.encoder(x[0])
        pred_noise = self.diffusion(noisy_y, cond, t, x[1])
        return pred_noise