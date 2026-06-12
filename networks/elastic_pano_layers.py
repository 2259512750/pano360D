import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elastic_layers import ElasticConv2d, ElasticLayerNorm, ElasticLinear
from .pano_layers import window_partition, window_reverse
from timm.models.layers import to_2tuple


def _make_coord(shape, device, flatten=True):
    coord_seqs = []
    for n in shape:
        r = 1.0 / n
        seq = -1.0 + r + (2.0 * r) * torch.arange(n, device=device).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing="ij"), dim=-1)
    return ret.view(-1, ret.shape[-1]) if flatten else ret


def _rotation_points(coord_, beta):
    coord = coord_.clone()
    beta = torch.as_tensor(beta, device=coord.device, dtype=coord.dtype) * (math.pi / 2.0)
    coord[..., 0] = coord[..., 0] * (math.pi / 2.0) + (math.pi / 2.0)
    coord[..., 1] = coord[..., 1] * math.pi

    new_theta = torch.arccos(
        -torch.sin(beta) * torch.sin(coord[..., 0]) * torch.cos(coord[..., 1])
        + torch.cos(beta) * torch.cos(coord[..., 0])
    )
    new_phi = torch.arctan2(
        torch.sin(coord[..., 0]) * torch.sin(coord[..., 1]),
        torch.cos(beta) * torch.sin(coord[..., 0]) * torch.cos(coord[..., 1])
        + torch.sin(beta) * torch.cos(coord[..., 0]),
    )
    new_coord = torch.zeros_like(coord)
    new_coord[..., 0] = (new_theta - (math.pi / 2.0)) / (math.pi / 2.0)
    new_coord[..., 1] = new_phi / math.pi
    return new_coord


def _rotation_map(coord_, im, window_size):
    """coord_: [B,nH,nW,ws**2,2], im: [B,H,W,C]"""
    b, n_h, n_w = coord_.shape[:3]
    pos = coord_.view(b, n_h, n_w, window_size, window_size, 2)
    pos = pos.permute(0, 1, 3, 2, 4, 5).reshape(b, n_h * window_size, n_w * window_size, 2)
    new_im = torch.nn.functional.grid_sample(
        im.permute(0, 3, 1, 2),
        pos.flip(-1),
        mode="nearest",
        align_corners=False,
    )
    return new_im.permute(0, 2, 3, 1)


def _lookup_to_coord_map(coord_, window_size):
    b, n_h, n_w = coord_.shape[:3]
    return (
        coord_.view(b, n_h, n_w, window_size, window_size, 2)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(b, n_h * window_size, n_w * window_size, 2)
    )


def _spherical_distance(q_coord, k_coord, eps=1e-6):
    q_coord = q_coord.float()
    k_coord = k_coord.float()
    q_lat = q_coord[..., 0] * (math.pi / 2.0)
    q_lon = q_coord[..., 1] * math.pi
    k_lat = k_coord[..., 0] * (math.pi / 2.0)
    k_lon = k_coord[..., 1] * math.pi

    cos_d = (
        torch.sin(q_lat) * torch.sin(k_lat)
        + torch.cos(q_lat) * torch.cos(k_lat) * torch.cos(q_lon - k_lon)
    )
    return torch.acos(cos_d.clamp(-1 + eps, 1 - eps))


def rotation_process(h, w, window_size, x, return_coords=False):
    """Device-safe copy of the rotation process from pano_layers.py.

    Args:
        x: [B, H, W, C]
    """
    b = x.shape[0]
    n_h = h // window_size
    n_w = w // window_size
    device = x.device

    template = _make_coord([window_size, window_size], device=device)
    template[:, 0] = template[:, 0] / n_h
    template[:, 1] = template[:, 1] / n_w
    template = template.view(1, 1, 1, template.shape[0], template.shape[1]).repeat(b, n_h, n_w, 1, 1)

    lookup_table = torch.zeros([b, n_h, n_w, window_size ** 2, 2], device=device, dtype=x.dtype)

    for i in range(n_h):
        latitude = 2.0 * (i + 0.5) / n_h - 1.0
        rotated_window_points = _rotation_points(template[:, i], latitude)
        lookup_table[:, i] = rotated_window_points

    for j in range(n_w):
        longitude = (j + 0.5) / n_w
        lookup_table[:, :, j, :, 1] -= 2.0 * (0.5 - longitude)

    lookup_table[..., 1][lookup_table[..., 1] > 1] -= 2
    lookup_table[..., 1][lookup_table[..., 1] < -1] += 2
    lookup_table[..., 0].clamp_(-1, 1)

    rotated = _rotation_map(lookup_table, x, window_size)
    if return_coords:
        return rotated, _lookup_to_coord_map(lookup_table, window_size)
    return rotated


class ElasticMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.super_hidden_dim = hidden_features
        self.fc1 = ElasticLinear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = ElasticLinear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, active_in_dim, active_hidden_dim, active_out_dim):
        x = self.fc1(x, active_out_features=active_hidden_dim, active_in_features=active_in_dim)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x, active_out_features=active_out_dim, active_in_features=active_hidden_dim)
        x = self.drop(x)

        # Keep the activation magnitude closer across sampled widths.
        if active_hidden_dim < self.super_hidden_dim:
            x = x * (float(self.super_hidden_dim) / float(active_hidden_dim))
        return x


class ElasticConvMlp(nn.Module):
    """PVT-style FFN: fc1 -> depthwise 3x3 conv -> GELU -> fc2."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.super_hidden_dim = hidden_features
        self.fc1 = ElasticLinear(in_features, hidden_features)
        self.dwconv = ElasticConv2d(hidden_features, hidden_features, kernel_size=3, padding=1, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = ElasticLinear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, active_in_dim, active_hidden_dim, active_out_dim, h, w):
        b, l, _ = x.shape
        x = self.fc1(x, active_out_features=active_hidden_dim, active_in_features=active_in_dim)
        x_map = x.transpose(1, 2).contiguous().view(b, active_hidden_dim, h, w)
        x_map = self.dwconv(
            x_map,
            active_out_channels=active_hidden_dim,
            active_in_channels=active_hidden_dim,
            active_groups=active_hidden_dim,
        )
        x = x_map.flatten(2).transpose(1, 2).contiguous()
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x, active_out_features=active_out_dim, active_in_features=active_hidden_dim)
        x = self.drop(x)
        if active_hidden_dim < self.super_hidden_dim:
            x = x * (float(self.super_hidden_dim) / float(active_hidden_dim))
        return x


class ElasticWindowAttention(nn.Module):
    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        spherical_decay=False,
        spherical_decay_renorm=False,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = to_2tuple(window_size)
        self.num_heads = num_heads
        self.spherical_decay = spherical_decay
        self.spherical_decay_renorm = spherical_decay_renorm
        if self.spherical_decay:
            self.sph_decay_logit = nn.Parameter(torch.full((num_heads,), -4.0))

        self.q = ElasticLinear(dim, dim, bias=qkv_bias)
        self.k = ElasticLinear(dim, dim, bias=qkv_bias)
        self.v = ElasticLinear(dim, dim, bias=qkv_bias)
        self.rpe_table = ElasticConv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.proj = ElasticLinear(dim, dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x,
        y,
        mask,
        h,
        w,
        active_dim,
        active_num_heads,
        q_coord_windows=None,
        k_coord_windows=None,
    ):
        b_, n, _ = x.shape
        ws_h, ws_w = self.window_size
        if ws_h != ws_w:
            raise NotImplementedError("ElasticWindowAttention currently assumes square windows.")
        if active_dim % active_num_heads != 0:
            raise ValueError(f"active_dim={active_dim} must be divisible by active_num_heads={active_num_heads}.")

        head_dim = active_dim // active_num_heads
        scale = head_dim ** -0.5

        q = self.q(x, active_out_features=active_dim, active_in_features=active_dim)
        k = self.k(y, active_out_features=active_dim, active_in_features=active_dim)
        v = self.v(x, active_out_features=active_dim, active_in_features=active_dim)

        q_windows = q.view(-1, ws_h, ws_w, active_dim)
        q_windows = window_reverse(q_windows, ws_h, h, w).permute(0, 3, 1, 2)
        residual_windows = self.rpe_table(
            q_windows,
            active_out_channels=active_dim,
            active_in_channels=active_dim,
            active_groups=active_dim,
        )
        residual_windows = residual_windows.permute(0, 2, 3, 1)
        lepe_windows = window_partition(residual_windows, ws_h).view(-1, ws_h * ws_w, active_dim)

        q = q.reshape(b_, n, active_num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b_, n, active_num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b_, n, active_num_heads, head_dim).permute(0, 2, 1, 3)

        attn = (q * scale) @ k.transpose(-2, -1)
        if mask is not None:
            n_w = mask.shape[0]
            attn = attn.view(b_ // n_w, n_w, active_num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, active_num_heads, n, n)

        attn = self.softmax(attn)
        if self.spherical_decay:
            if q_coord_windows is None or k_coord_windows is None:
                raise ValueError("q_coord_windows and k_coord_windows are required when spherical_decay=True.")
            dist = _spherical_distance(
                q_coord_windows[:, :, None, :],
                k_coord_windows[:, None, :, :],
            )
            alpha = F.softplus(self.sph_decay_logit[:active_num_heads]).view(1, active_num_heads, 1, 1)
            decay = torch.exp(-alpha * dist[:, None, :, :]).to(dtype=attn.dtype)
            attn = attn * decay
            if self.spherical_decay_renorm:
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, active_dim)
        x = x + lepe_windows
        x = self.proj(x, active_out_features=active_dim, active_in_features=active_dim)
        x = self.proj_drop(x)
        return x


class ElasticPanoBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=4,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        rotation=True,
        localconv=True,
        interact=True,
        spherical_decay=False,
        spherical_decay_renorm=False,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.rotation = rotation
        self.localconv = localconv
        self.interact = interact
        self.spherical_decay = spherical_decay

        self.norm1 = ElasticLayerNorm(dim)
        self.attn = ElasticWindowAttention(
            dim,
            window_size=window_size,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
            spherical_decay=spherical_decay,
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.norm2 = ElasticLayerNorm(dim)
        self.mlp = ElasticMlp(dim, int(dim * mlp_ratio), dim, drop=drop)
        self.convffn = ElasticConvMlp(dim, int(dim * mlp_ratio), dim, drop=drop)
        self.pos = ElasticConv2d(dim, dim, kernel_size=7, padding=3, groups=dim)

    def forward(self, x, active_dim, active_num_heads, h, w, active_ffn_type="mlp"):
        if h % self.window_size != 0 or w % self.window_size != 0:
            raise ValueError(
                f"Feature size {(h, w)} must be divisible by window_size={self.window_size}."
            )

        b, l, _ = x.shape
        shortcut = x

        # Conditional positional encoding, aligned with the current PanoLayer.
        x_map = x.reshape(b, h, w, active_dim).permute(0, 3, 1, 2).contiguous()
        pos = self.pos(
            x_map,
            active_out_channels=active_dim,
            active_in_channels=active_dim,
            active_groups=active_dim,
        )
        x = x + pos.permute(0, 2, 3, 1).flatten(1, 2)

        x = self.norm1(x, active_features=active_dim)
        x_map = x.view(b, h, w, active_dim)
        q_coord_map = None
        k_coord_map = None
        if self.rotation:
            if self.spherical_decay:
                v_map, k_coord_map = rotation_process(h, w, self.window_size, x_map, return_coords=True)
            else:
                v_map = rotation_process(h, w, self.window_size, x_map)
        else:
            v_map = x_map
            if self.spherical_decay:
                k_coord_map = _make_coord([h, w], device=x.device, flatten=False).to(dtype=x.dtype).unsqueeze(0).expand(b, -1, -1, -1)

        if self.spherical_decay:
            q_coord_map = _make_coord([h, w], device=x.device, flatten=False).to(dtype=x.dtype).unsqueeze(0).expand(b, -1, -1, -1)

        x_windows = window_partition(x_map, self.window_size).view(-1, self.window_size ** 2, active_dim)
        v_windows = window_partition(v_map, self.window_size).view(-1, self.window_size ** 2, active_dim)
        if self.spherical_decay:
            q_coord_windows = window_partition(q_coord_map, self.window_size).view(-1, self.window_size ** 2, 2)
            k_coord_windows = window_partition(k_coord_map, self.window_size).view(-1, self.window_size ** 2, 2)
        else:
            q_coord_windows = None
            k_coord_windows = None

        attn_windows = self.attn(
            x_windows,
            v_windows,
            mask=None,
            h=h,
            w=w,
            active_dim=active_dim,
            active_num_heads=active_num_heads,
            q_coord_windows=q_coord_windows,
            k_coord_windows=k_coord_windows,
        )

        x = window_reverse(
            attn_windows.view(-1, self.window_size, self.window_size, active_dim),
            self.window_size,
            h,
            w,
        )
        x = x.view(b, l, active_dim)
        x = shortcut + x

        active_mlp_hidden = max(1, int(round(active_dim * self.mlp_ratio)))
        normed = self.norm2(x, active_features=active_dim)
        if active_ffn_type == "convffn":
            ffn_out = self.convffn(
                normed,
                active_in_dim=active_dim,
                active_hidden_dim=active_mlp_hidden,
                active_out_dim=active_dim,
                h=h,
                w=w,
            )
        elif active_ffn_type == "mlp":
            ffn_out = self.mlp(
                normed,
                active_in_dim=active_dim,
                active_hidden_dim=active_mlp_hidden,
                active_out_dim=active_dim,
            )
        else:
            raise ValueError(f"Unsupported active_ffn_type={active_ffn_type!r}")
        x = x + ffn_out
        return x


class ElasticPanoLayer(nn.Module):
    def __init__(
        self,
        max_embed_dim,
        max_depth,
        max_num_heads,
        window_size=4,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        rotation=True,
        localconv=True,
        interact=True,
        spherical_decay=False,
        spherical_decay_renorm=False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ElasticPanoBlock(
                    dim=max_embed_dim,
                    num_heads=max_num_heads,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    attn_drop=attn_drop,
                    rotation=rotation,
                    localconv=localconv,
                    interact=interact,
                    spherical_decay=spherical_decay,
                    spherical_decay_renorm=spherical_decay_renorm,
                )
                for _ in range(max_depth)
            ]
        )
        self.norm = ElasticLayerNorm(max_embed_dim)

    def forward(self, x, active_dim, active_depth, active_heads, active_ffn_type="mlp"):
        b, _, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)

        for i in range(int(active_depth)):
            x = self.blocks[i](
                x,
                active_dim=active_dim,
                active_num_heads=active_heads,
                h=h,
                w=w,
                active_ffn_type=active_ffn_type,
            )

        x = self.norm(x, active_features=active_dim)
        return x.view(b, h, w, active_dim).permute(0, 3, 1, 2).contiguous()
