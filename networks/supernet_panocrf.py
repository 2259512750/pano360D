import copy
import random
from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .elastic_layers import ElasticConv2d
from .elastic_pano_layers import ElasticPanoLayer
from .models import register
from .pano_model import GatedBiFusion_block, TPViTBranch


def create_weight_map(h, w, device, dtype=torch.float32):
    """ERP latitude weight map with pixel-center sampling."""
    row_idx = torch.arange(h, device=device, dtype=dtype)
    lat = (torch.pi / 2.0) - (torch.pi * (row_idx + 0.5) / h)
    weight = torch.cos(lat).clamp_min(0.0)
    return weight.view(1, 1, h, 1).expand(1, 1, h, w)


class ElasticUp(nn.Module):
    def __init__(self, max_in_ch_skip, max_in_ch_up, max_out_ch):
        super().__init__()
        self.conv = ElasticConv2d(max_in_ch_skip + max_in_ch_up, max_out_ch, kernel_size=3, padding=1)

    def forward(self, x_up, x_skip, active_ch_up, active_ch_skip, active_ch_out):
        x_up = F.interpolate(x_up, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x_skip, x_up], dim=1)
        return self.conv(
            x,
            active_out_channels=active_ch_out,
            active_in_channels=active_ch_skip + active_ch_up,
        )


class ElasticDispHead(nn.Module):
    def __init__(self, max_input_dim):
        super().__init__()
        self.conv = ElasticConv2d(max_input_dim, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, active_in_dim, scale=4):
        x = self.sigmoid(self.conv(x, active_out_channels=1, active_in_channels=active_in_dim))
        if scale > 1:
            x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
        return x


# -----------------------------------------------------------------------------
# Default search space
# -----------------------------------------------------------------------------
DEFAULT_SEARCH_SPACE = OrderedDict(
    [
        ("layer3", {"dims": [640, 768, 1024], "depths": [1, 2], "head_candidates": [16, 32], "max_heads": 32, "ffn_types": ["mlp", "convffn"]}),
        ("layer2", {"dims": [320, 384, 512], "depths": [1, 2], "head_candidates": [8, 16, 32], "max_heads": 32, "ffn_types": ["mlp", "convffn"]}),
        ("layer1", {"dims": [160, 192, 256], "depths": [1, 2], "head_candidates": [4, 8, 16], "max_heads": 16, "ffn_types": ["mlp", "convffn"]}),
        ("layer0", {"dims": [80, 96, 128], "depths": [1, 2], "head_candidates": [2, 4, 8], "max_heads": 8, "ffn_types": ["mlp", "convffn"]}),
    ]
)


@register("supernet_panocrf")
@register("supernet_hybrid_panocrf")
class SupernetHybridPanoCRF(nn.Module):
    """AutoFormer-style one-shot supernet aligned to the current HybridPanoCRF."""

    def __init__(
        self,
        img_size=128,
        in_chans=3,
        crf_depth=2,
        rotation=True,
        localconv=True,
        interact=True,
        spherical_decay=False,
        spherical_decay_layers=None,
        spherical_decay_renorm=False,
        dropout=0.0,
        max_depth=10.0,
        search_space: Optional[Dict[str, Dict[str, List[int]]]] = None,
        **kwargs,
    ):
        super().__init__()
        self.max_depth = float(max_depth)
        self.dropout = float(dropout)
        self.spherical_decay = bool(spherical_decay)
        self.spherical_decay_layers = tuple(spherical_decay_layers or ["layer3", "layer2", "layer1", "layer0"])
        self.search_space = OrderedDict(copy.deepcopy(search_space or DEFAULT_SEARCH_SPACE))
        self.layer_order = list(self.search_space.keys())

        def use_spherical_decay(layer_name: str) -> bool:
            return bool(spherical_decay) and layer_name in self.spherical_decay_layers

        # stage maxima are inferred from the active search space
        self.stage_max_dims = OrderedDict((name, max(spec["dims"])) for name, spec in self.search_space.items())
        self.stage_max_depths = OrderedDict((name, max(spec["depths"])) for name, spec in self.search_space.items())
        self.stage_max_heads = OrderedDict((name, int(spec["max_heads"])) for name, spec in self.search_space.items())

        print("=> [Supernet] Loading ConvNeXt-V2-Tiny from timm...")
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

        # encoder + fusion stay fixed; only the decoder supernet changes.
        self.fusion0 = GatedBiFusion_block(ch_1=768, ch_2=512, r_2=4, ch_int=512, ch_out=512, drop_rate=self.dropout)
        self.fusion1 = GatedBiFusion_block(ch_1=384, ch_2=256, r_2=2, ch_int=256, ch_out=256, drop_rate=self.dropout)
        self.fusion2 = GatedBiFusion_block(ch_1=192, ch_2=128, r_2=2, ch_int=128, ch_out=128, drop_rate=self.dropout)
        self.fusion3 = GatedBiFusion_block(ch_1=96, ch_2=64, r_2=2, ch_int=64, ch_out=64, drop_rate=self.dropout)

        # decoder maxima depend on the active search space
        d3 = self.stage_max_dims["layer3"]
        d2 = self.stage_max_dims["layer2"]
        d1 = self.stage_max_dims["layer1"]
        d0 = self.stage_max_dims["layer0"]

        self.conv_adapter = ElasticConv2d(512, d3, kernel_size=1)
        self.layer_3 = ElasticPanoLayer(
            d3,
            self.stage_max_depths["layer3"],
            self.stage_max_heads["layer3"],
            window_size=4,
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer3"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_3 = ElasticUp(256, d3, d2)

        self.layer_2 = ElasticPanoLayer(
            d2,
            self.stage_max_depths["layer2"],
            self.stage_max_heads["layer2"],
            window_size=4,
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer2"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_2 = ElasticUp(128, d2, d1)

        self.layer_1 = ElasticPanoLayer(
            d1,
            self.stage_max_depths["layer1"],
            self.stage_max_heads["layer1"],
            window_size=4,
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer1"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.up_1 = ElasticUp(64, d1, d0)

        self.layer_0 = ElasticPanoLayer(
            d0,
            self.stage_max_depths["layer0"],
            self.stage_max_heads["layer0"],
            window_size=4,
            rotation=rotation,
            localconv=localconv,
            interact=interact,
            drop=self.dropout,
            attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer0"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.disp_head = ElasticDispHead(d0)

        self.max_config = self.sample_config(mode="max")
        self.min_config = self.sample_config(mode="min")

    # ------------------------------------------------------------------
    # config helpers
    # ------------------------------------------------------------------
    def _valid_heads(self, layer_name: str, dim: int) -> List[int]:
        spec = self.search_space[layer_name]
        valid = []
        for h in spec["head_candidates"]:
            if h > spec["max_heads"]:
                continue
            if dim % h != 0:
                continue
            head_dim = dim // h
            if 16 <= head_dim <= 64:
                valid.append(h)
        if not valid:
            valid = [h for h in spec["head_candidates"] if h <= spec["max_heads"] and dim % h == 0]
        if not valid:
            raise ValueError(f"No valid head count for {layer_name} with dim={dim}.")
        return sorted(valid)

    def sample_config(self, mode: str = "random", rng: Optional[random.Random] = None):
        rng = rng or random
        cfg = OrderedDict()
        for name in self.layer_order:
            spec = self.search_space[name]
            dims = sorted(spec["dims"])
            depths = sorted(spec["depths"])

            if mode == "max":
                dim = dims[-1]
                depth = depths[-1]
                heads = self._valid_heads(name, dim)[-1]
                ffn_type = spec.get("ffn_types", ["mlp"])[-1]
            elif mode == "min":
                dim = dims[0]
                depth = depths[0]
                heads = self._valid_heads(name, dim)[0]
                ffn_type = spec.get("ffn_types", ["mlp"])[0]
            elif mode == "random":
                dim = rng.choice(dims)
                depth = rng.choice(depths)
                heads = rng.choice(self._valid_heads(name, dim))
                ffn_type = rng.choice(spec.get("ffn_types", ["mlp"]))
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            cfg[name] = {"dim": int(dim), "depth": int(depth), "heads": int(heads), "ffn_type": str(ffn_type)}
        return cfg

    def mutate_config(self, cfg, prob=0.2, rng: Optional[random.Random] = None):
        rng = rng or random
        new_cfg = OrderedDict((k, dict(v)) for k, v in cfg.items())
        for name in self.layer_order:
            spec = self.search_space[name]
            if rng.random() < prob:
                new_cfg[name]["dim"] = int(rng.choice(sorted(spec["dims"])))
                new_cfg[name]["heads"] = int(rng.choice(self._valid_heads(name, new_cfg[name]["dim"])))
            if rng.random() < prob:
                new_cfg[name]["depth"] = int(rng.choice(sorted(spec["depths"])))
            if rng.random() < prob:
                new_cfg[name]["ffn_type"] = str(rng.choice(spec.get("ffn_types", ["mlp"])))
        return new_cfg

    def crossover_config(self, cfg_a, cfg_b, rng: Optional[random.Random] = None):
        rng = rng or random
        out = OrderedDict()
        for name in self.layer_order:
            donor = cfg_a if rng.random() < 0.5 else cfg_b
            out[name] = dict(donor[name])
        return out

    def sample_train_configs(self, strategy: str = "autoformer", rng: Optional[random.Random] = None):
        rng = rng or random
        if strategy == "autoformer":
            return [self.sample_config(mode="random", rng=rng)]
        if strategy == "sandwich":
            return [self.max_config, self.min_config, self.sample_config(mode="random", rng=rng)]
        raise ValueError(f"Unsupported strategy: {strategy}")

    def export_subnet_config(self, cfg=None):
        """Export the searched subnet as a plain architecture description.

        Useful for the next step: instantiate a fixed non-supernet model from the
        selected architecture instead of keeping the whole supernet for deployment.
        """
        cfg = cfg or self.max_config
        return {
            "decoder_arch": OrderedDict((k, dict(v)) for k, v in cfg.items()),
            "max_depth": self.max_depth,
        }

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, others=None, config=None):
        x = x.float()
        b, _, h, w = x.shape
        weight_map = create_weight_map(h, w, x.device, x.dtype).expand(b, -1, -1, -1)
        rgbw = torch.cat([x, weight_map], dim=1)

        config = config or self.max_config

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

        c3 = config["layer3"]
        x3 = self.conv_adapter(fus0, active_out_channels=c3["dim"], active_in_channels=512)
        e3 = self.layer_3(
            x3,
            active_dim=c3["dim"],
            active_depth=c3["depth"],
            active_heads=c3["heads"],
            active_ffn_type=c3["ffn_type"],
        )

        c2 = config["layer2"]
        f2 = self.up_3(e3, fus1, active_ch_up=c3["dim"], active_ch_skip=256, active_ch_out=c2["dim"])
        e2 = self.layer_2(
            f2,
            active_dim=c2["dim"],
            active_depth=c2["depth"],
            active_heads=c2["heads"],
            active_ffn_type=c2["ffn_type"],
        )

        c1 = config["layer1"]
        f1 = self.up_2(e2, fus2, active_ch_up=c2["dim"], active_ch_skip=128, active_ch_out=c1["dim"])
        e1 = self.layer_1(
            f1,
            active_dim=c1["dim"],
            active_depth=c1["depth"],
            active_heads=c1["heads"],
            active_ffn_type=c1["ffn_type"],
        )

        c0 = config["layer0"]
        f0 = self.up_1(e1, fus3, active_ch_up=c1["dim"], active_ch_skip=64, active_ch_out=c0["dim"])
        e0 = self.layer_0(
            f0,
            active_dim=c0["dim"],
            active_depth=c0["depth"],
            active_heads=c0["heads"],
            active_ffn_type=c0["ffn_type"],
        )

        disp = self.disp_head(e0, active_in_dim=c0["dim"], scale=4)
        depth = disp * self.max_depth
        return {"pred_depth": depth.float()}
