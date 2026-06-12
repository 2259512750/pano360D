# -*- coding: utf-8 -*-
import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


from .PSA import PanoSelfAttention
from .equisamplingpoint import genSamplingPattern
# 务必确保 layers.py 中已经添加了 class Upsample
from .layers import Conv3x3, ConvBlock, Upsample
from .resnet_rgbw import resnet18, resnet34, resnet50, resnet101, resnet152


# =========================================================
# 工具：球面/TP 几何投影函数
# =========================================================
def _erp_dirs(H, W, device):
    """生成 ERP 图像每个像素对应的 3D 方向向量"""
    ys = torch.linspace(0.5, H - 0.5, H, device=device) / H
    xs = torch.linspace(0.5, W - 0.5, W, device=device) / W
    v, u = torch.meshgrid(ys, xs, indexing="ij")
    lon = (u - 0.5) * 2 * math.pi
    lat = (0.5 - v) * math.pi
    clat = torch.cos(lat)
    x = clat * torch.cos(lon)
    y = torch.sin(lat)
    z = clat * torch.sin(lon)
    dirs = torch.stack([x, y, z], dim=-1)
    return F.normalize(dirs, dim=-1)


def _rot_from_lonlat(lon, lat, device):
    f = torch.stack([
        torch.cos(lat) * torch.cos(lon),
        torch.sin(lat),
        torch.cos(lat) * torch.sin(lon)
    ], dim=-1)
    f = F.normalize(f, dim=-1)
    up_g = torch.tensor([0.0, 1.0, 0.0], device=device).expand_as(f)
    r = torch.cross(up_g, f, dim=-1)
    r = F.normalize(r, dim=-1)
    u = torch.cross(f, r, dim=-1)
    u = F.normalize(u, dim=-1)
    return r, u, f


def _erp_grid_from_world(dir_world):
    x, y, z = dir_world[..., 0], dir_world[..., 1], dir_world[..., 2]
    lon = torch.atan2(z, x)
    lat = torch.asin(torch.clamp(y, -1, 1))
    gx = lon / math.pi
    gy = - 2.0 * lat / math.pi
    return torch.stack([gx, gy], dim=-1)


def _tp_planes(tp_size, fov_rad, device):
    t = math.tan(fov_rad / 2.0)
    ys = torch.linspace(-1.0, 1.0, tp_size, device=device)
    xs = torch.linspace(-1.0, 1.0, tp_size, device=device)
    v, u = torch.meshgrid(ys, xs, indexing="ij")
    x = u * t
    y = v * t
    z = torch.ones_like(x)
    planes = torch.stack([x, y, z], dim=-1)
    return F.normalize(planes, dim=-1)


# =========================================================
# 基础模块定义
# =========================================================
class PatchEmbed(nn.Module):
    def __init__(self, in_ch, embed_dim, patch=16):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)
        B, C, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x, (Hp, Wp)


def _make_encoder_layers(embed_dim, n_heads=4, mlp_ratio=4, depth=4, drop=0.0):
    layer = nn.TransformerEncoderLayer(
        d_model=embed_dim, nhead=n_heads,
        dim_feedforward=embed_dim * mlp_ratio,
        dropout=drop, batch_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, num_layers=depth)


class ChannelPool(nn.Module):
    def forward(self, x):
        max_tensor = torch.max(x, 1)[0].unsqueeze(1)
        mean_tensor = torch.mean(x, 1).unsqueeze(1)
        return torch.cat((max_tensor, mean_tensor), dim=1)


class Conv(nn.Module):
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding=(kernel_size - 1) // 2, bias=bias)
        self.relu = nn.ReLU(inplace=True) if relu else None
        self.bn = nn.BatchNorm2d(out_dim) if bn else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None: x = self.bn(x)
        if self.relu is not None: x = self.relu(x)
        return x


class Residual(nn.Module):
    def __init__(self, inp_dim, out_dim):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(inp_dim)
        self.conv1 = Conv(inp_dim, int(out_dim / 2), 1, relu=False)
        self.bn2 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv2 = Conv(int(out_dim / 2), int(out_dim / 2), 3, relu=False)
        self.bn3 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv3 = Conv(int(out_dim / 2), out_dim, 1, relu=False)
        self.skip_layer = Conv(inp_dim, out_dim, 1, relu=False)
        self.need_skip = inp_dim != out_dim

    def forward(self, x):
        residual = self.skip_layer(x) if self.need_skip else x
        out = self.relu(self.bn1(x))
        out = self.conv1(out);
        out = self.relu(self.bn2(out));
        out = self.conv2(out)
        out = self.relu(self.bn3(out));
        out = self.conv3(out)
        out += residual
        return out


class BiFusion_block(nn.Module):
    def __init__(self, ch_1, ch_2, r_2, ch_int, ch_out, drop_rate=0.):
        super().__init__()
        self.fc1 = nn.Conv2d(ch_2, ch_2 // r_2, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(ch_2 // r_2, ch_2, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.compress = ChannelPool()
        self.spatial = Conv(2, 1, 7, bn=True, relu=False, bias=False)
        self.W_g = Conv(ch_1, ch_int, 1, bn=True, relu=False)
        self.W_x = Conv(ch_2, ch_int, 1, bn=True, relu=False)
        self.W = Conv(ch_int, ch_int, 3, bn=True, relu=True)
        self.residual = Residual(ch_1 + ch_2 + ch_int, ch_out)
        self.dropout = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, g, x):
        bp = self.W(self.W_g(g) * self.W_x(x))
        g_att = self.sigmoid(self.spatial(self.compress(g))) * g
        x_att = self.sigmoid(self.fc2(self.relu(self.fc1(x.mean((2, 3), keepdim=True))))) * x
        fuse = self.residual(torch.cat([g_att, x_att, bp], 1))
        return self.dropout(fuse)


# =========================================================
# PanoFormer 模块
# =========================================================


class GatedBiFusion_block(nn.Module):
    """BiFusion with a learnable confidence gate.

    The original BiFusion output is preserved, then blended with a lightweight
    projected skip mixture using a spatial-channel gate. This usually behaves
    more robustly than a fixed fusion rule when ERP and TP branches have
    different reliability across regions.
    """
    def __init__(self, ch_1, ch_2, r_2, ch_int, ch_out, drop_rate=0., gate_hidden_ratio=4, gate_floor=0.10):
        super().__init__()
        self.fuse = BiFusion_block(ch_1, ch_2, r_2, ch_int, ch_out, drop_rate)
        self.proj_g = nn.Conv2d(ch_1, ch_out, kernel_size=1, bias=False)
        self.proj_x = nn.Conv2d(ch_2, ch_out, kernel_size=1, bias=False)
        hidden = max(ch_out // gate_hidden_ratio, 16)
        self.gate = nn.Sequential(
            nn.Conv2d(ch_out * 2, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch_out, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gate_floor = gate_floor

    def forward(self, g, x, return_gate=False):
        fused = self.fuse(g, x)
        g_skip = self.proj_g(g)
        x_skip = self.proj_x(x)
        skip_mix = 0.5 * (g_skip + x_skip)

        alpha = self.gate(torch.cat([g_skip, x_skip], dim=1))
        alpha = self.gate_floor + (1.0 - self.gate_floor) * alpha
        out = alpha * fused + (1.0 - alpha) * skip_mix

        if return_gate:
            return out, alpha
        return out


class LeFF(nn.Module):
    def __init__(self, dim=32, hidden_dim=128, act_layer=nn.GELU):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim), act_layer())
        self.dwconv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, groups=hidden_dim, kernel_size=3, stride=1, padding=1),
            act_layer())
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(self, x, H, W):
        # x: (B, N, C_in)
        B, N, C_in = x.size()
        x = self.linear1(x)
        # x: (B, N, C_hidden)


        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)

        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.linear2(x)
        return x


class PanoformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, win_size=8, mlp_ratio=4., drop_path=0.,
                 norm_layer=nn.LayerNorm, ref_point=None):
        super().__init__()
        self.dim = dim
        self.H, self.W = input_resolution
        self.norm1 = norm_layer(dim)
        self.attn = PanoSelfAttention(num_heads, dim, k=9,
                                      last_feat_height=self.H, last_feat_width=self.W,
                                      scales=1, dropout=0, need_attn=False)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = LeFF(dim, int(dim * mlp_ratio))
        self.ref_point = ref_point

    def forward(self, x):
        B, L, C = x.shape
        x1 = self.norm1(x)
        x1 = x1.view(B, self.H, self.W, C)
        x1 = self.attn(x1, x1.unsqueeze(0), self.ref_point.repeat(B, 1, 1, 1, 1))
        x1 = x1.view(B, L, C)
        x = x + self.drop_path(x1)
        x = x + self.drop_path(self.mlp(self.norm2(x), self.H, self.W))
        return x


class BasicPanoformerLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, win_size,
                 mlp_ratio=4., drop_path=0., norm_layer=nn.LayerNorm, ref_point=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            PanoformerBlock(dim, input_resolution, num_heads, win_size, mlp_ratio,
                            drop_path[i] if isinstance(drop_path, list) else drop_path,
                            norm_layer, ref_point)
            for i in range(depth)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class OutputProj(nn.Module):
    def __init__(self, in_channel=32, out_channel=1, input_resolution=(256, 512)):
        super().__init__()
        self.H, self.W = input_resolution
        self.proj = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        B, L, C = x.shape
        H, W = self.H, self.W
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x = self.proj(x)
        return x


class TPViTBranch(nn.Module):
    def __init__(self,
                 in_ch=4, embed_dim=64, tp_size=128, fov_deg=90,
                 tp_rows=4, tp_cols=8, patch=16, depth=4, n_heads=4, mlp_ratio=4,
                 dropout=0.0):
        super().__init__()
        self.in_ch = in_ch
        self.embed_dim = embed_dim
        self.tp_size = tp_size
        self.fov = math.radians(fov_deg)
        self.tp_rows, self.tp_cols = tp_rows, tp_cols
        self.K = tp_rows * tp_cols

        self.patch_embed = PatchEmbed(in_ch, embed_dim, patch=patch)
        self.encoder = _make_encoder_layers(embed_dim, n_heads, mlp_ratio, depth, drop=dropout)

        self.proj0 = nn.Conv2d(embed_dim, 32, 1)
        self.proj1 = nn.Conv2d(embed_dim, 64, 1)
        self.proj2 = nn.Conv2d(embed_dim, 128, 1)
        self.proj3 = nn.Conv2d(embed_dim, 256, 1)
        self.proj4 = nn.Conv2d(embed_dim, 512, 1)

        self._built = False
        self._cache_key = None

    def _build_cameras(self, device):
        lat_max = math.radians(60.0)
        lat_grid = torch.linspace(-lat_max, lat_max, self.tp_rows, device=device)
        lon_grid = torch.linspace(0, 2 * math.pi, self.tp_cols + 1, device=device)[:-1]
        lat, lon = torch.meshgrid(lat_grid, lon_grid, indexing="ij")
        r, u, f = _rot_from_lonlat(lon[..., None], lat[..., None], device)
        self.cam_r = r.reshape(-1, 3)
        self.cam_u = u.reshape(-1, 3)
        self.cam_f = f.reshape(-1, 3)

    def _build_grids(self, H, W, device):
        # 1. TP -> ERP 的采样网格
        tp_planes = _tp_planes(self.tp_size, self.fov, device)  # (tp,tp,3)
        erp_grids_tp = []
        for k in range(self.K):
            r = self.cam_r[k].view(1, 1, 3)
            u = self.cam_u[k].view(1, 1, 3)
            f = self.cam_f[k].view(1, 1, 3)
            dirs = (tp_planes[..., 0:1] * r + tp_planes[..., 1:2] * u + tp_planes[..., 2:3] * f)
            dirs = F.normalize(dirs, dim=-1)
            grid = _erp_grid_from_world(dirs)  # (tp,tp,2)
            erp_grids_tp.append(grid.unsqueeze(0))  # (1,tp,tp,2)
        self.erp_grid_from_tp = torch.stack(erp_grids_tp, dim=0)  # (K,1,tp,tp,2)

        # 2. ERP -> TP 的投影权重（用于 Feature 反投影）
        sizes = [(H // 2, W // 2), (H // 4, W // 4), (H // 8, W // 8), (H // 16, W // 16), (H // 32, W // 32)]
        self.tp_grid_to, self.tp_weight = {}, {}
        t = math.tan(self.fov / 2.0)
        for (Hs, Ws) in sizes:
            dirs = _erp_dirs(Hs, Ws, device)  # (Hs,Ws,3)
            d = dirs.view(1, Hs, Ws, 3)
            grids_k, weights_k = [], []
            for k in range(self.K):
                r = self.cam_r[k].view(1, 1, 1, 3)
                u = self.cam_u[k].view(1, 1, 1, 3)
                f = self.cam_f[k].view(1, 1, 1, 3)
                denom = (d * f).sum(-1, keepdim=True)
                x = (d * r).sum(-1, keepdim=True) / (denom + 1e-8)
                y = (d * u).sum(-1, keepdim=True) / (denom + 1e-8)
                gx = x / t;
                gy = y / t
                grid = torch.cat([gx, gy], dim=-1)  # (1,Hs,Ws,2)
                # 只有投影在视锥内的点才有效
                mask = (denom > 0) & (gx.abs() <= 1) & (gy.abs() <= 1)

                weight = torch.where(mask.squeeze(-1), denom.squeeze(-1), torch.zeros_like(denom.squeeze(-1)))

                grids_k.append(grid);
                weights_k.append(weight)
            self.tp_grid_to[(Hs, Ws)] = torch.stack(grids_k, dim=0)  # (K,1,Hs,Ws,2)
            self.tp_weight[(Hs, Ws)] = torch.stack(weights_k, dim=0)  # (K,1,Hs,Ws)

    def _maybe_build(self, H, W, device):
        key = (H, W, device.type)
        if (not self._built) or (self._cache_key != key):
            self._build_cameras(device)
            self._build_grids(H, W, device)
            self._built = True
            self._cache_key = key

    @torch.no_grad()
    def _make_tp_images(self, x_erp):
        B, C, H, W = x_erp.shape
        device = x_erp.device
        self._maybe_build(H, W, device)
        tps = []
        for k in range(self.K):
            grid = self.erp_grid_from_tp[k].to(device).expand(B, -1, -1, -1)
            tp = F.grid_sample(x_erp, grid, mode="bilinear", padding_mode="border", align_corners=False)
            tps.append(tp)
        x_tp = torch.stack(tps, dim=1)
        return x_tp

    def forward(self, x_erp_rgbw):
        B, C, H, W = x_erp_rgbw.shape
        device = x_erp_rgbw.device
        self._maybe_build(H, W, device)

        x_tp = self._make_tp_images(x_erp_rgbw)
        BK = B * self.K
        x_tp = x_tp.view(BK, C, self.tp_size, self.tp_size)

        tokens, (Hp, Wp) = self.patch_embed(x_tp)
        tokens = self.encoder(tokens)
        feat = tokens.transpose(1, 2).reshape(BK, self.embed_dim, Hp, Wp)

        f0 = feat  # 8x8
        f1 = F.avg_pool2d(feat, 2)  # 4x4
        f2 = F.avg_pool2d(feat, 4)  # 2x2
        f3 = F.avg_pool2d(feat, 8)  # 1x1
        f4 = f3  # 复用 1x1
        fs = [f0, f1, f2, f3, f4]

        sizes = [(H // 2, W // 2), (H // 4, W // 4), (H // 8, W // 8), (H // 16, W // 16), (H // 32, W // 32)]
        outs = []
        for si, (Hs, Ws) in enumerate(sizes):
            f_tp = fs[si].view(B, self.K, self.embed_dim, fs[si].shape[-2], fs[si].shape[-1])
            acc = torch.zeros(B, self.embed_dim, Hs, Ws, device=device)
            wsum = torch.zeros(B, 1, Hs, Ws, device=device) + 1e-8
            for k in range(self.K):
                grid = self.tp_grid_to[(Hs, Ws)][k].to(device).expand(B, -1, -1, -1)
                w = self.tp_weight[(Hs, Ws)][k].to(device).expand(B, -1, -1)
                src = f_tp[:, k]
                warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                acc = acc + warped * w.unsqueeze(1)
                wsum = wsum + w.unsqueeze(1)
            outs.append(acc / wsum)

        conv0 = self.proj0(outs[0])
        conv1 = self.proj1(outs[1])
        conv2 = self.proj2(outs[2])
        conv3 = self.proj3(outs[3])
        conv4 = self.proj4(outs[4])
        return {"conv0": conv0, "conv1": conv1, "conv2": conv2, "conv3": conv3, "conv4": conv4}


# =========================================================
# Panoformer 主类
# =========================================================
class Panoformer(nn.Module):
    def __init__(self,
                 img_size=128, in_chans=3,
                 embed_dim=32,
                 depths=[2, 2, 2, 2, 2, 2, 2, 2, 2],
                 num_heads=[1, 2, 4, 8, 16, 16, 8, 4, 2],
                 win_size=8, mlp_ratio=4.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=False,
                 max_depth=80.0, **kwargs):
        super().__init__()

        # =======================================================
        # 1. 初始化现代 CNN (以 ConvNeXt-V2-Tiny 为例)
        # =======================================================
        # in_chans=4: 自动处理你的 [RGB + Weight Map] 4通道输入
        # features_only=True: 自动剔除分类头，只返回 4 个 stage 的特征图
        # pretrained=True: 自动下载 ImageNet 预训练权重
        self.encoder = timm.create_model(
            'convnextv2_tiny',
            pretrained=True,
            in_chans=4,
            features_only=True,
            out_indices=(0, 1, 2, 3)  # 输出 4 个尺度的特征
        )


        # 获取 ConvNeXt-Tiny 4个阶段的输出通道数:[96, 192, 384, 768]
        # (注：ResNet18 原来是[64, 128, 256, 512])
        cnn_chs = self.encoder.feature_info.channels()

        self.max_depth = max_depth

        self.fusion0 = BiFusion_block(ch_1=cnn_chs[3], ch_2=512, r_2=4, ch_int=512, ch_out=512)  # cnn 768, vit 512
        self.fusion1 = BiFusion_block(ch_1=cnn_chs[2], ch_2=256, r_2=2, ch_int=256, ch_out=256)  # cnn 384, vit 256
        self.fusion2 = BiFusion_block(ch_1=cnn_chs[1], ch_2=128, r_2=2, ch_int=128, ch_out=128)  # cnn 192, vit 128
        self.fusion3 = BiFusion_block(ch_1=cnn_chs[0], ch_2=64, r_2=2, ch_int=64, ch_out=64)  # cnn 96,  vit 64
        self.conv_stem = nn.Conv2d(4, 32, kernel_size=3, padding=1)
        self.fusion4 = BiFusion_block(ch_1=32, ch_2=32, r_2=2, ch_int=32, ch_out=32)
        # num_layer = 18;
        # pretrained = True
        # encoder = {18: resnet18, 34: resnet34, 50: resnet50, 101: resnet101, 152: resnet152}
        # self.encoder = encoder[num_layer](pretrained)

        self.tpvit = TPViTBranch(
            in_ch=4, embed_dim=64,
            tp_size=128, fov_deg=90,
            tp_rows=4, tp_cols=8,
            patch=16, depth=4, n_heads=4, mlp_ratio=4)

        self.embed_dim = embed_dim
        self.win_size = win_size
        self.mlp_ratio = mlp_ratio

        self.register_buffer("ref_point256x512", genSamplingPattern(256, 512, 3, 3))
        self.register_buffer("ref_point128x256", genSamplingPattern(128, 256, 3, 3))
        self.register_buffer("ref_point64x128", genSamplingPattern(64, 128, 3, 3))
        self.register_buffer("ref_point32x64", genSamplingPattern(32, 64, 3, 3))
        self.register_buffer("ref_point16x32", genSamplingPattern(16, 32, 3, 3))
        self.register_buffer("ref_point8x16", genSamplingPattern(8, 16, 3, 3))

        num_enc_layers = len(depths) // 2
        enc_dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths[:num_enc_layers]))]
        dec_dpr = enc_dpr[::-1]

        self.upsample_0 = Upsample(512, embed_dim * 8, input_resolution=(8, 16))
        self.decoderlayer_0 = BasicPanoformerLayer(dim=embed_dim * 8, input_resolution=(16, 32),
                                                   depth=depths[5], num_heads=num_heads[5],
                                                   win_size=win_size, mlp_ratio=self.mlp_ratio,
                                                   drop_path=dec_dpr[:depths[5]], norm_layer=norm_layer,
                                                   ref_point=self.ref_point16x32)

        self.upsample_1 = Upsample(512, 128, input_resolution=(16, 32))
        self.decoderlayer_1 = BasicPanoformerLayer(dim=128, input_resolution=(32, 64),
                                                   depth=depths[6], num_heads=num_heads[6],
                                                   win_size=win_size, mlp_ratio=self.mlp_ratio,
                                                   drop_path=dec_dpr[sum(depths[5:6]):sum(depths[5:7])],
                                                   norm_layer=norm_layer, ref_point=self.ref_point32x64)

        self.upsample_2 = Upsample(256, 64, input_resolution=(32, 64))
        self.decoderlayer_2 = BasicPanoformerLayer(dim=64, input_resolution=(64, 128),
                                                   depth=depths[7], num_heads=num_heads[7],
                                                   win_size=win_size, mlp_ratio=self.mlp_ratio,
                                                   drop_path=dec_dpr[sum(depths[5:7]):sum(depths[5:8])],
                                                   norm_layer=norm_layer, ref_point=self.ref_point64x128)

        self.upsample_3 = Upsample(128, 32, input_resolution=(64, 128))
        self.decoderlayer_3 = BasicPanoformerLayer(dim=32, input_resolution=(128, 256),
                                                   depth=depths[8], num_heads=num_heads[8],
                                                   win_size=win_size, mlp_ratio=self.mlp_ratio,
                                                   drop_path=dec_dpr[sum(depths[5:8]):sum(depths[5:9])],
                                                   norm_layer=norm_layer, ref_point=self.ref_point128x256)

        self.upsample_4 = Upsample(64, 32, input_resolution=(128, 256))
        self.decoderlayer_4 = BasicPanoformerLayer(dim=32, input_resolution=(256, 512),
                                                   depth=depths[8], num_heads=num_heads[8],
                                                   win_size=win_size, mlp_ratio=self.mlp_ratio,
                                                   drop_path=dec_dpr[sum(depths[5:8]):sum(depths[5:9])],
                                                   norm_layer=norm_layer, ref_point=self.ref_point256x512)

        self.output_proj = OutputProj(in_channel=32, out_channel=1, input_resolution=(256, 512))

    def forward(self, x, w):
        x = x.float()
        w = w.float()

        rgbw = torch.cat([x, w], dim=1)

        cnn_feats = self.encoder(rgbw)
        fc1, fc2, fc3, fc4 = cnn_feats[0], cnn_feats[1], cnn_feats[2], cnn_feats[3]

        # 为了适配最浅层的 fusion4，我们对原图做个简单卷积
        fc0 = self.conv_stem(rgbw)

        tp = self.tpvit(rgbw)

        conv0, conv1, conv2, conv3, conv4 = tp["conv0"], tp["conv1"], tp["conv2"], tp["conv3"], tp["conv4"]

        fus0 = self.fusion0(fc4, conv4)
        fus1 = self.fusion1(fc3, conv3)
        fus2 = self.fusion2(fc2, conv2)
        fus3 = self.fusion3(fc1, conv1)
        fus4 = self.fusion4(fc0, conv0)

        def to_seq(feat):
            B, C, H, W = feat.shape
            return feat.view(B, C, H * W).transpose(1, 2).contiguous()

        d0 = self.upsample_0(to_seq(fus0))
        d0 = self.decoderlayer_0(d0)

        d1_in = torch.cat([d0, to_seq(fus1)], dim=-1)
        d1 = self.upsample_1(d1_in)
        d1 = self.decoderlayer_1(d1)

        d2_in = torch.cat([d1, to_seq(fus2)], dim=-1)
        d2 = self.upsample_2(d2_in)
        d2 = self.decoderlayer_2(d2)

        d3_in = torch.cat([d2, to_seq(fus3)], dim=-1)
        d3 = self.upsample_3(d3_in)
        d3 = self.decoderlayer_3(d3)

        d4_in = torch.cat([d3, to_seq(fus4)], dim=-1)
        d4 = self.upsample_4(d4_in)
        d4 = self.decoderlayer_4(d4)

        y = self.output_proj(d4)
        y = torch.sigmoid(y) * self.max_depth

        return {"pred_depth": y}
