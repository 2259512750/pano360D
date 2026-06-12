
import json
from pathlib import Path
from typing import Dict, Optional, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .models import register
from .pano_layers import PanoLayer
from .pano_model import GatedBiFusion_block, TPViTBranch


def create_weight_map(h, w, device, dtype=torch.float32):
    row_idx = torch.arange(h, device=device, dtype=dtype)
    lat = (torch.pi / 2.0) - (torch.pi * (row_idx + 0.5) / h)
    weight = torch.cos(lat).clamp_min(0.0)
    return weight.view(1, 1, h, 1).expand(1, 1, h, w)


def _parse_arch_container(obj):
    if isinstance(obj, dict):
        for key in ["arch", "decoder_arch", "searched_arch"]:
            if key in obj and isinstance(obj[key], dict):
                cand = obj[key]
                if all(k in cand for k in ["layer0", "layer1", "layer2", "layer3"]):
                    return cand
        if all(k in obj for k in ["layer0", "layer1", "layer2", "layer3"]):
            return obj
    raise ValueError("Could not find decoder architecture in the provided object.")


def load_arch_file(path: str) -> Dict[str, Dict[str, Union[int, str]]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Architecture file not found: {path}")

    suffix = p.suffix.lower()
    if suffix in [".yaml", ".yml"]:
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    elif suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raise ValueError(f"Unsupported architecture file format: {p.suffix}")

    arch = _parse_arch_container(raw)
    out = {}
    for layer_name in ["layer3", "layer2", "layer1", "layer0"]:
        cfg = arch[layer_name]
        out[layer_name] = {
            "dim": int(cfg["dim"]),
            "depth": int(cfg["depth"]),
            "heads": int(cfg["heads"]),
            "ffn_type": str(cfg.get("ffn_type", "mlp")),
        }
    return out


class FixedUp(nn.Module):
    def __init__(self, in_ch_skip: int, in_ch_up: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch_skip + in_ch_up, out_ch, kernel_size=3, padding=1)

    def forward(self, x_up, x_skip):
        x_up = F.interpolate(x_up, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x_skip, x_up], dim=1)
        return self.conv(x)


class FixedDispHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(input_dim, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, scale=4, return_lowres=False):
        low = self.sigmoid(self.conv(x))
        x = low
        if scale > 1:
            x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
        if return_lowres:
            return x, low
        return x


@register("fixed_panocrf")
@register("searched_panocrf")
class FixedPanoCRF(nn.Module):
    """Fixed decoder subnet instantiated from a searched architecture file."""

    def __init__(
        self,
        arch_path: Optional[str] = None,
        decoder_arch: Optional[Dict[str, Dict[str, Union[int, str]]]] = None,
        img_size=128,
        in_chans=3,
        rotation=True,
        localconv=True,
        interact=True,
        spherical_decay=False,
        spherical_decay_layers=None,
        spherical_decay_renorm=False,
        dropout=0.0,
        max_depth=10.0,
        **kwargs,
    ):
        super().__init__()
        self.max_depth = float(max_depth)
        self.dropout = float(dropout)
        self.spherical_decay = bool(spherical_decay)
        self.spherical_decay_layers = tuple(spherical_decay_layers or ["layer3", "layer2", "layer1", "layer0"])

        def use_spherical_decay(layer_name: str) -> bool:
            return bool(spherical_decay) and layer_name in self.spherical_decay_layers

        if decoder_arch is None:
            if arch_path is None:
                raise ValueError("Either arch_path or decoder_arch must be provided.")
            decoder_arch = load_arch_file(arch_path)
        else:
            decoder_arch = _parse_arch_container(decoder_arch)

        self.decoder_arch = {}
        for name in ["layer3", "layer2", "layer1", "layer0"]:
            cfg = decoder_arch[name]
            self.decoder_arch[name] = {
                "dim": int(cfg["dim"]),
                "depth": int(cfg["depth"]),
                "heads": int(cfg["heads"]),
                "ffn_type": str(cfg.get("ffn_type", "mlp")),
            }

        print("=> Loading ConvNeXt-V2-Tiny from timm...")
        self.encoder = timm.create_model(
            "convnextv2_tiny",
            pretrained=True,
            in_chans=4,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

        self.tpvit = TPViTBranch(
            in_ch=4,
            embed_dim=64,
            tp_size=128,
            fov_deg=90,
            tp_rows=4,
            tp_cols=8,
            patch=16,
            depth=4,
            n_heads=4,
            mlp_ratio=4,
            dropout=self.dropout,
        )

        self.fusion0 = GatedBiFusion_block(ch_1=768, ch_2=512, r_2=4, ch_int=512, ch_out=512, drop_rate=self.dropout)
        self.fusion1 = GatedBiFusion_block(ch_1=384, ch_2=256, r_2=2, ch_int=256, ch_out=256, drop_rate=self.dropout)
        self.fusion2 = GatedBiFusion_block(ch_1=192, ch_2=128, r_2=2, ch_int=128, ch_out=128, drop_rate=self.dropout)
        self.fusion3 = GatedBiFusion_block(ch_1=96, ch_2=64, r_2=2, ch_int=64, ch_out=64, drop_rate=self.dropout)

        c3 = self.decoder_arch["layer3"]["dim"]
        c2 = self.decoder_arch["layer2"]["dim"]
        c1 = self.decoder_arch["layer1"]["dim"]
        c0 = self.decoder_arch["layer0"]["dim"]

        self.conv_adapter = nn.Conv2d(512, c3, kernel_size=1)
        self.layer_3 = PanoLayer(
            embed_dim=c3,
            window_size=4,
            num_heads=self.decoder_arch["layer3"]["heads"],
            depth=self.decoder_arch["layer3"]["depth"],
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            ffn_type=self.decoder_arch["layer3"]["ffn_type"],
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer3"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_3 = FixedUp(256, c3, c2)

        self.layer_2 = PanoLayer(
            embed_dim=c2,
            window_size=4,
            num_heads=self.decoder_arch["layer2"]["heads"],
            depth=self.decoder_arch["layer2"]["depth"],
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            ffn_type=self.decoder_arch["layer2"]["ffn_type"],
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer2"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_2 = FixedUp(128, c2, c1)

        self.layer_1 = PanoLayer(
            embed_dim=c1,
            window_size=4,
            num_heads=self.decoder_arch["layer1"]["heads"],
            depth=self.decoder_arch["layer1"]["depth"],
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            ffn_type=self.decoder_arch["layer1"]["ffn_type"],
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer1"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_1 = FixedUp(64, c1, c0)

        self.layer_0 = PanoLayer(
            embed_dim=c0,
            window_size=4,
            num_heads=self.decoder_arch["layer0"]["heads"],
            depth=self.decoder_arch["layer0"]["depth"],
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            ffn_type=self.decoder_arch["layer0"]["ffn_type"],
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer0"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.disp_head = FixedDispHead(c0)

    def forward(self, x, others=None):
        x = x.float()
        b, _, h, w = x.shape
        weight_map = create_weight_map(h, w, x.device, x.dtype).expand(b, -1, -1, -1)
        rgbw = torch.cat([x, weight_map], dim=1)

        cnn_feats = self.encoder(rgbw)
        fc1 = cnn_feats[0].contiguous()
        fc2 = cnn_feats[1].contiguous()
        fc3 = cnn_feats[2].contiguous()
        fc4 = cnn_feats[3].contiguous()

        tp = self.tpvit(rgbw)
        conv4 = tp["conv4"].contiguous()
        conv3 = tp["conv3"].contiguous()
        conv2 = tp["conv2"].contiguous()
        conv1 = tp["conv1"].contiguous()

        fus0 = self.fusion0(fc4, conv4)
        fus1 = self.fusion1(fc3, conv3)
        fus2 = self.fusion2(fc2, conv2)
        fus3 = self.fusion3(fc1, conv1)

        x3 = self.conv_adapter(fus0)
        e3 = self.layer_3(x3)

        f2 = self.up_3(e3, fus1)
        e2 = self.layer_2(f2)

        f1 = self.up_2(e2, fus2)
        e1 = self.layer_1(f1)

        f0 = self.up_1(e1, fus3)
        e0 = self.layer_0(f0)

        disp, disp_low = self.disp_head(e0, scale=4, return_lowres=True)
        depth = disp * self.max_depth
        return {"pred_depth": depth.float(), "pred_disp_low": disp_low.float()}
