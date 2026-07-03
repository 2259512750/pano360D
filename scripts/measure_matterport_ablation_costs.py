#!/usr/bin/env python3
"""Measure module-level Params/Latency for Matterport3D ablation rows.

This script intentionally benchmarks only the compared operators, not the whole
depth-estimation network:

* feature fusion table: one feature-fusion operator per row
* decoder table: one attention / CRF-attention operator per row

The output CSV can be passed to
`scripts/build_matterport_ablation_tables.py --cost-csv`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "tmp" / "model_cost" / "matterport_ablation_module_costs.csv"
DEFAULT_TABLE_OUTPUT = PROJECT_ROOT / "tmp" / "matterport_ablation_tables.tex"
DEFAULT_OURS_RESULT = PROJECT_ROOT / "tmp" / "eval_matterport3d" / "result.txt"

METRIC_RESULT_KEYS = (
    "encoder_convnext_efficientvit",
    "encoder_convnext_pvt",
    "encoder_resnet_vit",
    "encoder_mobileone_vit",
    "branch_cnn_only",
    "branch_vit_only",
    "fusion_add_conv",
    "fusion_cat_conv",
    "decoder_regular_mhsa",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--crf-depth", type=int, default=2)
    parser.add_argument("--fusion-channels", type=int, default=64)
    parser.add_argument("--fusion-feature-scale", type=int, default=4)
    parser.add_argument("--attention-channels", type=int, default=512)
    parser.add_argument("--attention-heads", type=int, default=16)
    parser.add_argument("--attention-feature-scale", type=int, default=32)
    parser.add_argument("--pano-window-size", type=int, default=4)
    parser.add_argument("--newcrf-window-size", type=int, default=7)
    parser.add_argument("--panoformer-k", type=int, default=9)
    parser.add_argument("--elite360d-channels", type=int, default=64)
    parser.add_argument("--elite360d-points", type=int, default=80)
    parser.add_argument("--elite360d-feature-scale", type=int, default=4)
    parser.add_argument("--elite360d-chunk-size", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument(
        "--build-table",
        action="store_true",
        help="Rebuild the ablation table with this module-cost CSV after benchmarking.",
    )
    parser.add_argument("--table-output", type=Path, default=DEFAULT_TABLE_OUTPUT)
    parser.add_argument("--ours-result", type=Path, default=DEFAULT_OURS_RESULT)
    return parser.parse_args()


def setup_cuda(gpu: str) -> torch.device:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because several panorama modules allocate CUDA masks internally.")
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda:0")


def prepend_project_root() -> None:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


@contextlib.contextmanager
def prepend_sys_path(path: Path):
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(path_str)


def load_module_from_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def count_params(module: nn.Module) -> tuple[float, float]:
    params = sum(p.numel() for p in module.parameters()) / 1e6
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad) / 1e6
    return params, trainable


def make_random_inputs(specs: list[tuple[int, int, int]], batch_size: int, device: torch.device):
    return [torch.randn(batch_size, c, h, w, device=device) for c, h, w in specs]


def make_random_tokens(specs: list[tuple[int, int, int]], batch_size: int, device: torch.device):
    return [torch.randn(batch_size, h * w, c, device=device) for c, h, w in specs]


def run_latency(
    module: nn.Module,
    forward_fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    use_amp: bool,
) -> float:
    module.eval()
    torch.cuda.empty_cache()
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            with torch.cuda.amp.autocast(enabled=use_amp):
                forward_fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(max(1, iters)):
            with torch.cuda.amp.autocast(enabled=use_amp):
                forward_fn()
        end.record()
        torch.cuda.synchronize()
    return float(start.elapsed_time(end) / max(1, iters))


class LightweightBiFuseOperator(nn.Module):
    """Single BiFuse operator with same-channel inputs.

    The four-scale wrapper, branch adapters, and depth decoder are excluded so
    this follows the lightweight-operator cost convention used by comparison
    fusion tables.
    """

    def __init__(self, channels: int, dropout: float = 0.0, gated: bool = False):
        super().__init__()
        from networks.pano_model import BiFusion_block, GatedBiFusion_block

        fusion_cls = GatedBiFusion_block if gated else BiFusion_block
        self.fusion = fusion_cls(
            channels,
            channels,
            r_2=2,
            ch_int=channels,
            ch_out=channels,
            drop_rate=float(dropout),
        )

    def forward(self, x1, x2):
        return self.fusion(x1, x2)


class LightweightAddConvOperator(nn.Module):
    """Single Add+Conv fusion operator with same-channel inputs."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, x1, x2):
        return self.out(x1 + x2)


class LightweightCatConvOperator(nn.Module):
    """Single Concat+Conv fusion operator with same-channel inputs."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.out = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, x1, x2):
        return self.out(torch.cat([x1, x2], dim=1))


class LightweightUniFuseOperator(nn.Module):
    """Single UniFuse-style gated fusion operator without projection/refinement wrappers."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 4, 16)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2):
        gate = self.gate(torch.cat([x1, x2], dim=1))
        return gate * x1 + (1.0 - gate) * x2


class LightweightDistortionAwareOperator(nn.Module):
    """Single latitude-aware fusion gate.

    This keeps only the distortion-aware fusion operator itself. Expensive
    branch projections and 3x3 output refinement are intentionally excluded.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2):
        from networks.CRF_pano import create_weight_map

        b, _, h, w = x1.shape
        latitude = create_weight_map(h, w, x1.device, x1.dtype).expand(b, -1, -1, -1)
        gate = self.gate(torch.cat([x1, x2, latitude], dim=1))
        return gate * x1 + (1.0 - gate) * x2


class LightweightGLPanoDepthOperator(nn.Module):
    """Single GLPanoDepth feature-fusion block, with global/local encoders excluded."""

    def __init__(self, channels: int):
        super().__init__()
        gl_root = PROJECT_ROOT / "baseline" / "GLPanoDepth-main"
        with prepend_sys_path(gl_root):
            sys.modules.pop("models", None)
            from models.TwoBranch import FeatureFusionBlock_ADD

        self.fusion = FeatureFusionBlock_ADD(channels)

    def forward(self, x1, x2):
        return self.fusion(x1, x2)


class PanoLayerGroup(nn.Module):
    def __init__(self, *, rotation: bool, spherical_decay: bool, crf_depth: int, dropout: float):
        super().__init__()
        from networks.pano_layers import PanoLayer

        specs = [
            ("layer3", 1024, 64),
            ("layer2", 512, 32),
            ("layer1", 256, 16),
            ("layer0", 128, 8),
        ]
        self.layers = nn.ModuleList(
            [
                PanoLayer(
                    embed_dim=dim,
                    window_size=4,
                    num_heads=heads,
                    depth=crf_depth,
                    rotation=rotation,
                    localconv=True,
                    interact=True,
                    ffn_type="mlp",
                    drop=dropout,
                    attn_drop=dropout,
                    spherical_decay=spherical_decay,
                    spherical_decay_renorm=False,
                )
                for _, dim, heads in specs
            ]
        )

    def forward(self, feats):
        return [layer(feat) for layer, feat in zip(self.layers, feats)]


class PanoWindowAttentionOperator(nn.Module):
    """Single PanoCRF/360CRF window-attention operator.

    This excludes PanoLayer/PanoBlock wrappers, FFN, normalization, upsampling,
    and repeated CRF depth. For 360CRF, the SWT/rotation window construction is
    also excluded so the row reflects only the attention calculation kernel.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        height: int,
        width: int,
        window_size: int,
        spherical_decay: bool,
        dropout: float,
    ):
        super().__init__()
        from networks.pano_layers import WindowAttention, window_partition, make_coord

        self.height = int(height)
        self.width = int(width)
        self.window_size = int(window_size)
        self.dim = int(dim)
        self.spherical_decay = bool(spherical_decay)
        self._window_partition = window_partition
        self._make_coord = make_coord
        self.attn = WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            attn_drop=dropout,
            proj_drop=dropout,
            spherical_decay=spherical_decay,
            spherical_decay_renorm=False,
        )

    def make_inputs(self, batch_size: int, device: torch.device):
        h = self.height
        w = self.width
        ws = self.window_size
        if h % ws != 0 or w % ws != 0:
            raise ValueError(f"Pano window attention requires H/W divisible by window_size, got {h}x{w}, ws={ws}.")
        x = torch.randn(batch_size, h, w, self.dim, device=device)
        y = torch.randn(batch_size, h, w, self.dim, device=device)
        x_windows = self._window_partition(x, ws).view(-1, ws * ws, self.dim)
        y_windows = self._window_partition(y, ws).view(-1, ws * ws, self.dim)
        if not self.spherical_decay:
            return x_windows, y_windows, None, None
        coords = self._make_coord([h, w], flatten=False).to(device=device, dtype=x.dtype)
        coords = coords.unsqueeze(0).expand(batch_size, -1, -1, -1)
        coord_windows = self._window_partition(coords, ws).view(-1, ws * ws, 2)
        return x_windows, y_windows, coord_windows, coord_windows

    def forward(self, x_windows, y_windows, q_coord_windows=None, k_coord_windows=None):
        return self.attn(
            x_windows,
            y_windows,
            mask=None,
            B=1,
            H=self.height,
            W=self.width,
            q_coord_windows=q_coord_windows,
            k_coord_windows=k_coord_windows,
        )


class NewCRFAttentionOperator(nn.Module):
    """Single NeWCRFs window-attention operator, excluding CRFBlock/MLP wrappers."""

    def __init__(self, *, dim: int, num_heads: int, window_size: int, dropout: float):
        super().__init__()
        module = load_module_from_file(
            "matterport_ablation_newcrf_layers",
            PROJECT_ROOT / "baseline" / "NeWCRFs" / "newcrfs" / "networks" / "newcrf_layers.py",
        )
        self.window_size = int(window_size)
        self.dim = int(dim)
        self.attn = module.WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            v_dim=dim,
            attn_drop=dropout,
            proj_drop=dropout,
        )

    def make_inputs(self, batch_size: int, num_windows: int, device: torch.device):
        n = self.window_size * self.window_size
        total_windows = max(1, int(batch_size) * int(num_windows))
        x = torch.randn(total_windows, n, self.dim, device=device)
        v = torch.randn(total_windows, n, self.dim, device=device)
        return x, v

    def forward(self, x, v):
        return self.attn(x, v, mask=None)


class NewCRFGroup(nn.Module):
    def __init__(self, crf_depth: int):
        super().__init__()
        module = load_module_from_file(
            "matterport_ablation_newcrf_layers",
            PROJECT_ROOT / "baseline" / "NeWCRFs" / "newcrfs" / "networks" / "newcrf_layers.py",
        )
        NewCRF = module.NewCRF
        self.layers = nn.ModuleList(
            [
                NewCRF(input_dim=1536, embed_dim=1024, v_dim=512, window_size=7, num_heads=32, depth=crf_depth),
                NewCRF(input_dim=768, embed_dim=512, v_dim=256, window_size=7, num_heads=16, depth=crf_depth),
                NewCRF(input_dim=384, embed_dim=256, v_dim=128, window_size=7, num_heads=8, depth=crf_depth),
                NewCRF(input_dim=192, embed_dim=128, v_dim=64, window_size=7, num_heads=4, depth=crf_depth),
            ]
        )

    def forward(self, xs, vs):
        return [layer(x, v) for layer, x, v in zip(self.layers, xs, vs)]


class PanoFormerDecoderGroup(nn.Module):
    def __init__(self, height: int, width: int, crf_depth: int):
        super().__init__()
        panoformer_root = PROJECT_ROOT / "baseline" / "PanoFormer" / "PanoFormer"
        with prepend_sys_path(panoformer_root):
            sys.modules.pop("network", None)
            from network.equisamplingpoint import genSamplingPattern
            from network.model import BasicPanoformerLayer

        # Match this project's decoder feature resolutions:
        # 16x32, 32x64, 64x128, 128x256 for a 512x1024 input.
        base_h = max(8, height // 32)
        base_w = max(16, width // 32)
        specs = [
            (512, 16, base_h * 1, base_w * 1),
            (256, 8, base_h * 2, base_w * 2),
            (128, 4, base_h * 4, base_w * 4),
            (64, 2, base_h * 8, base_w * 8),
        ]
        self.layers = nn.ModuleList()
        for dim, heads, h, w in specs:
            ref_point = genSamplingPattern(h, w, 3, 3)
            self.layers.append(
                BasicPanoformerLayer(
                    dim=dim,
                    output_dim=dim,
                    input_resolution=(h, w),
                    depth=crf_depth,
                    num_heads=heads,
                    win_size=8,
                    drop_path=0.0,
                    ref_point=ref_point,
                )
            )

    def forward(self, tokens):
        return [layer(token) for layer, token in zip(self.layers, tokens)]


class PanoFormerAttentionOperator(nn.Module):
    """Single PanoFormer PSA operator, excluding block residual/FFN wrappers."""

    def __init__(self, *, dim: int, num_heads: int, height: int, width: int, k: int):
        super().__init__()
        panoformer_root = PROJECT_ROOT / "baseline" / "PanoFormer" / "PanoFormer"
        with prepend_sys_path(panoformer_root):
            sys.modules.pop("network", None)
            from network.PSA import PanoSelfAttention
            from network.equisamplingpoint import genSamplingPattern

        self.height = int(height)
        self.width = int(width)
        self.dim = int(dim)
        self.attn = PanoSelfAttention(
            num_heads,
            dim,
            k=k,
            last_feat_height=self.height,
            last_feat_width=self.width,
            scales=1,
            dropout=0,
            need_attn=False,
        )
        self.register_buffer("ref_point", genSamplingPattern(self.height, self.width, 3, 3), persistent=False)

    def make_inputs(self, batch_size: int, device: torch.device):
        query = torch.randn(batch_size, self.height, self.width, self.dim, device=device)
        ref_point = self.ref_point.to(device=device, dtype=query.dtype).repeat(batch_size, 1, 1, 1, 1)
        return query, [query], ref_point

    def forward(self, query, keys, ref_point):
        return self.attn(query, keys, ref_point)


class Elite360DB2F(nn.Module):
    """Elite360D B2F module from the paper equations.

    This implements semantic-aware affinity attention, distance-aware affinity
    attention, and gated fusion. ERP/ICOSAP encoders are intentionally excluded
    because this table measures the fusion/attention module itself.
    """

    def __init__(self, channels: int = 64, chunk_size: int = 8192):
        super().__init__()
        self.channels = int(channels)
        self.chunk_size = int(chunk_size)
        c = self.channels
        self.scale = c ** -0.5

        self.q_s = nn.Linear(c, c)
        self.k_s = nn.Linear(c, c)
        self.v_s = nn.Linear(c, c)

        self.q_d = nn.Linear(c, c)
        self.k_d = nn.Linear(c, c)
        self.v_d = nn.Linear(c, c)
        self.spatial_proj = nn.Linear(3, c, bias=False)

        self.gate_sa = nn.Linear(2 * c, c)
        self.gate_da = nn.Linear(2 * c, c)

    def _distance_attention_chunk(self, q_d, k_d, v_d, erp_xyz, ico_xyz):
        # Eq. (4)-(7) in Elite360D: spatial distance embedding + semantic
        # distance embedding, summed over channels before softmax.
        spatial = torch.exp(-(erp_xyz[:, :, None, :] - ico_xyz[:, None, :, :]).abs())
        dis_sp = self.spatial_proj(spatial)
        dis_se = torch.exp(-(q_d[:, :, None, :] - k_d[:, None, :, :]).abs())
        attn = ((dis_sp + dis_se).sum(dim=-1) * self.scale).softmax(dim=-1)
        return attn @ v_d

    def forward(self, erp_feat, ico_feat, erp_xyz, ico_xyz):
        b, c, h, w = erp_feat.shape
        if c != self.channels:
            raise ValueError(f"Elite360DB2F expected {self.channels} channels, got {c}.")
        erp = erp_feat.flatten(2).transpose(1, 2)

        q_s = self.q_s(erp)
        k_s = self.k_s(ico_feat)
        v_s = self.v_s(ico_feat)
        attn_s = (q_s @ k_s.transpose(1, 2) * self.scale).softmax(dim=-1)
        f_sa = attn_s @ v_s

        q_d = self.q_d(erp)
        k_d = self.k_d(ico_feat)
        v_d = self.v_d(ico_feat)
        if self.chunk_size <= 0 or erp.shape[1] <= self.chunk_size:
            f_da = self._distance_attention_chunk(q_d, k_d, v_d, erp_xyz, ico_xyz)
        else:
            chunks = []
            for start in range(0, erp.shape[1], self.chunk_size):
                end = min(start + self.chunk_size, erp.shape[1])
                chunks.append(
                    self._distance_attention_chunk(
                        q_d[:, start:end],
                        k_d,
                        v_d,
                        erp_xyz[:, start:end],
                        ico_xyz,
                    )
                )
            f_da = torch.cat(chunks, dim=1)

        gate_input = torch.cat([f_sa, f_da], dim=-1)
        g_sa = torch.sigmoid(self.gate_sa(gate_input))
        g_da = torch.sigmoid(self.gate_da(gate_input))
        fused = g_sa * f_sa + g_da * f_da
        return fused.transpose(1, 2).reshape(b, c, h, w).contiguous()


def decoder_shapes(height: int, width: int, channels: list[int]) -> list[tuple[int, int, int]]:
    scales = (32, 16, 8, 4)
    return [(ch, max(1, height // scale), max(1, width // scale)) for ch, scale in zip(channels, scales)]


def equirect_xyz(height: int, width: int, batch_size: int, device: torch.device):
    ys = torch.linspace(0.5, height - 0.5, height, device=device)
    xs = torch.linspace(0.5, width - 0.5, width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    lon = (xx / width - 0.5) * (2.0 * math.pi)
    lat = (0.5 - yy / height) * math.pi
    coords = torch.stack(
        [
            torch.cos(lat) * torch.sin(lon),
            torch.sin(lat),
            torch.cos(lat) * torch.cos(lon),
        ],
        dim=-1,
    ).reshape(1, height * width, 3)
    return coords.repeat(batch_size, 1, 1)


def fibonacci_sphere_xyz(num_points: int, batch_size: int, device: torch.device):
    idx = torch.arange(num_points, device=device, dtype=torch.float32)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (idx + 0.5) / num_points
    radius = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = golden * idx
    coords = torch.stack([radius * torch.cos(theta), y, radius * torch.sin(theta)], dim=-1)
    return coords.reshape(1, num_points, 3).repeat(batch_size, 1, 1)


def build_jobs(args: argparse.Namespace, device: torch.device) -> list[dict[str, object]]:
    prepend_project_root()

    jobs: list[dict[str, object]] = []

    fusion_c = int(args.fusion_channels)
    fusion_scale = max(1, int(args.fusion_feature_scale))
    fusion_h = max(1, args.height // fusion_scale)
    fusion_w = max(1, args.width // fusion_scale)
    fusion_inputs = make_random_inputs(
        [(fusion_c, fusion_h, fusion_w), (fusion_c, fusion_h, fusion_w)],
        args.batch_size,
        device,
    )
    fusion_jobs = [
        ("fusion_add_conv", "Add + Conv", LightweightAddConvOperator(fusion_c, args.dropout)),
        ("fusion_cat_conv", "Concat + Conv", LightweightCatConvOperator(fusion_c, args.dropout)),
        ("fusion_bifuse", "BiFuse", LightweightBiFuseOperator(fusion_c, args.dropout, gated=False)),
        ("fusion_unifuse", "UniFuse", LightweightUniFuseOperator(fusion_c)),
        ("fusion_glpanodepth", "GLPanoDepth", LightweightGLPanoDepthOperator(fusion_c)),
        ("fusion_distortion_aware", "Distortion-Aware", LightweightDistortionAwareOperator(fusion_c)),
        ("fusion_ours", "Ours", LightweightBiFuseOperator(fusion_c, args.dropout, gated=True)),
    ]
    fusion_shape = f"x1=[{fusion_c},{fusion_h},{fusion_w}];x2=[{fusion_c},{fusion_h},{fusion_w}]"
    for key, method, module in fusion_jobs:
        module = module.to(device)
        jobs.append(
            {
                "key": key,
                "method": method,
                "category": "feature_fusion",
                "module_scope": "single_feature_fusion_operator",
                "input_shapes": fusion_shape,
                "module": module,
                "forward": lambda module=module: module(fusion_inputs[0], fusion_inputs[1]),
                "notes": (
                    "Only one feature-fusion operator is benchmarked. Four-scale wrappers, "
                    "branch adapters/projections, encoders, decoder, and depth head are excluded."
                ),
            }
        )

    attn_c = int(args.attention_channels)
    attn_heads = int(args.attention_heads)
    attn_scale = max(1, int(args.attention_feature_scale))
    attn_h = max(1, args.height // attn_scale)
    attn_w = max(1, args.width // attn_scale)
    pano_ws = int(args.pano_window_size)
    if attn_h % pano_ws != 0:
        attn_h = int(math.ceil(attn_h / pano_ws) * pano_ws)
    if attn_w % pano_ws != 0:
        attn_w = int(math.ceil(attn_w / pano_ws) * pano_ws)
    num_pano_windows = (attn_h // pano_ws) * (attn_w // pano_ws)
    for key, method, rotation, spherical_decay in [
        ("decoder_regular_mhsa", "Regular MHSA", False, False),
        ("decoder_360crf", "360CRF", True, False),
        ("decoder_ours", "Ours", True, True),
    ]:
        module = PanoWindowAttentionOperator(
            dim=attn_c,
            num_heads=attn_heads,
            height=attn_h,
            width=attn_w,
            window_size=pano_ws,
            spherical_decay=spherical_decay,
            dropout=args.dropout,
        ).to(device)
        pano_attn_inputs = module.make_inputs(args.batch_size, device)
        jobs.append(
            {
                "key": key,
                "method": method,
                "category": "decoder_attention",
                "module_scope": "single_pano_window_attention_operator",
                "input_shapes": (
                    f"windows={args.batch_size * num_pano_windows};N={pano_ws * pano_ws};"
                    f"C={attn_c};feature=[{attn_h},{attn_w}]"
                ),
                "module": module,
                "forward": lambda module=module, inputs=pano_attn_inputs: module(*inputs),
                "notes": (
                    "Only one WindowAttention operator is benchmarked. PanoLayer/PanoBlock wrappers, "
                    "norm, FFN, upsampling, depth head, CRF depth repeats, and SWT/rotation preprocessing are excluded. "
                    f"rotation_context={rotation}, spherical_decay={spherical_decay}."
                ),
            }
        )

    newcrf_ws = int(args.newcrf_window_size)
    newcrf_module = NewCRFAttentionOperator(
        dim=attn_c,
        num_heads=attn_heads,
        window_size=newcrf_ws,
        dropout=args.dropout,
    ).to(device)
    newcrf_inputs = newcrf_module.make_inputs(args.batch_size, num_pano_windows, device)
    jobs.append(
        {
            "key": "decoder_newcrfs",
            "method": "NeWCRFs",
            "category": "decoder_attention",
            "module_scope": "single_newcrf_window_attention_operator",
            "input_shapes": f"windows={args.batch_size * num_pano_windows};N={newcrf_ws * newcrf_ws};C={attn_c}",
            "module": newcrf_module,
            "forward": lambda module=newcrf_module, inputs=newcrf_inputs: module(*inputs),
            "notes": "Only one NeWCRFs WindowAttention operator is benchmarked; CRFBlock wrappers, FFN, encoder, upsampling, and head are excluded.",
        }
    )

    panoformer_module = PanoFormerAttentionOperator(
        dim=attn_c,
        num_heads=attn_heads,
        height=attn_h,
        width=attn_w,
        k=int(args.panoformer_k),
    ).to(device)
    panoformer_inputs = panoformer_module.make_inputs(args.batch_size, device)
    jobs.append(
        {
            "key": "decoder_panoformer",
            "method": "PanoFormer",
            "category": "decoder_attention",
            "module_scope": "single_panoformer_psa_operator",
            "input_shapes": f"query=[{attn_c},{attn_h},{attn_w}];scales=1;k={int(args.panoformer_k)}",
            "module": panoformer_module,
            "forward": lambda module=panoformer_module, inputs=panoformer_inputs: module(*inputs),
            "notes": "Only one PanoFormer PSA operator is benchmarked; residual, norm, LeFF/FFN, and repeated decoder blocks are excluded.",
        }
    )

    elite_h = max(1, args.height // max(1, args.elite360d_feature_scale))
    elite_w = max(1, args.width // max(1, args.elite360d_feature_scale))
    elite_c = int(args.elite360d_channels)
    elite_n = int(args.elite360d_points)
    elite_module = Elite360DB2F(elite_c, args.elite360d_chunk_size).to(device)
    elite_erp = torch.randn(args.batch_size, elite_c, elite_h, elite_w, device=device)
    elite_ico = torch.randn(args.batch_size, elite_n, elite_c, device=device)
    elite_erp_xyz = equirect_xyz(elite_h, elite_w, args.batch_size, device)
    elite_ico_xyz = fibonacci_sphere_xyz(elite_n, args.batch_size, device)
    jobs.append(
        {
            "key": "decoder_elite360d",
            "method": "Elite360D",
            "category": "decoder_attention",
            "module_scope": "elite360d_b2f_sa_da_gated_fusion",
            "input_shapes": f"erp=[{elite_c},{elite_h},{elite_w}];ico=[{elite_n},{elite_c}]",
            "module": elite_module,
            "forward": lambda module=elite_module: module(elite_erp, elite_ico, elite_erp_xyz, elite_ico_xyz),
            "notes": (
                "Elite360D B2F from paper equations with SA, DA, and gated fusion. "
                "ERP backbone, ICOSAP point encoder, and decoder are excluded."
            ),
        }
    )

    return jobs


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "key",
        "row_key",
        "method",
        "category",
        "module_scope",
        "input_size",
        "input_shapes",
        "batch_size",
        "precision",
        "params_m",
        "trainable_params_m",
        "latency_ms",
        "fps",
        "warmup",
        "iters",
        "device",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def result_override_args() -> list[str]:
    args: list[str] = []
    for key in METRIC_RESULT_KEYS:
        result_path = PROJECT_ROOT / "tmp" / f"eval_{key}" / "result.txt"
        if result_path.exists():
            args.extend(["--result", f"{key}={result_path}"])
    return args


def build_table(cost_csv: Path, table_output: Path, ours_result: Path) -> None:
    import subprocess

    cmd = [
        sys.executable,
        "scripts/build_matterport_ablation_tables.py",
        "--ours-result",
        str(ours_result),
        "--cost-csv",
        str(cost_csv),
        "--format",
        "latex",
        "--output",
        str(table_output),
    ]
    cmd.extend(result_override_args())
    print("$ " + " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    args = parse_args()
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    table_output = args.table_output if args.table_output.is_absolute() else PROJECT_ROOT / args.table_output
    device = setup_cuda(args.gpu)
    jobs = build_jobs(args, device)

    rows: list[dict[str, object]] = []
    failures: list[tuple[str, str]] = []
    for job in jobs:
        key = str(job["key"])
        module = job["module"]
        assert isinstance(module, nn.Module)
        forward_fn = job["forward"]
        assert callable(forward_fn)
        print(f"=> Measure module: {key}", flush=True)
        try:
            params_m, trainable_params_m = count_params(module)
            latency_ms = run_latency(
                module,
                forward_fn,
                warmup=args.warmup,
                iters=args.iters,
                use_amp=args.amp,
            )
            rows.append(
                {
                    "key": key,
                    "row_key": key,
                    "method": job["method"],
                    "category": job["category"],
                    "module_scope": job["module_scope"],
                    "input_size": f"{args.height}x{args.width}",
                    "input_shapes": job["input_shapes"],
                    "batch_size": args.batch_size,
                    "precision": "amp" if args.amp else "fp32",
                    "params_m": f"{params_m:.6f}",
                    "trainable_params_m": f"{trainable_params_m:.6f}",
                    "latency_ms": f"{latency_ms:.6f}",
                    "fps": f"{1000.0 / latency_ms:.6f}" if latency_ms > 0 else "",
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "device": torch.cuda.get_device_name(device),
                    "notes": job["notes"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((key, f"{type(exc).__name__}: {exc}"))
            print(f"FAILED {key}: {type(exc).__name__}: {exc}", flush=True)
            if not args.keep_going:
                break

    write_rows(output, rows)
    print(f"Saved module cost CSV: {output}")

    if failures:
        print("Failures:")
        for key, message in failures:
            print(f"- {key}: {message}")
        if not args.keep_going:
            raise SystemExit(1)

    if args.build_table:
        build_table(output, table_output, args.ours_result)

    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
