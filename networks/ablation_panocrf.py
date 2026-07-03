import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .CRF_pano import create_weight_map
from .models import register
from .pano_layers import PanoLayer
from .pano_model import BiFusion_block, GatedBiFusion_block, TPViTBranch
from .panocrf import DispHead, Up


CNN_TARGET_CHANNELS = [96, 192, 384, 768]
VIT_TARGET_CHANNELS = [64, 128, 256, 512]
FUSED_CHANNELS = [64, 128, 256, 512]
CRF_DIMS = [128, 256, 512, 1024]


def _is_disabled(value):
    return str(value).lower() in {"", "none", "null", "false", "off", "0"}


def _as_tuple(value):
    if value is None:
        return None
    if isinstance(value, str):
        return tuple(int(v.strip()) for v in value.split(",") if v.strip())
    return tuple(int(v) for v in value)


def _resize_like(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def _make_projection(in_channels, out_channels):
    if int(in_channels) == int(out_channels):
        return nn.Identity()
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)


def _default_out_indices(model_name):
    name = str(model_name).lower()
    if any(key in name for key in ("resnet", "resnext", "mobileone", "mobilenet")):
        return (1, 2, 3, 4)
    return (0, 1, 2, 3)


def _default_cnn_model(branch):
    branch = str(branch).lower()
    if branch in {"convnext", "convnextv2", "ours"}:
        return "convnextv2_tiny"
    if branch == "resnet":
        return "resnet18"
    if branch == "mobileone":
        return "mobileone_s0"
    return branch


def _default_vit_model(branch):
    branch = str(branch).lower()
    if branch in {"vit", "tpvit", "ours"}:
        return "tpvit"
    if branch == "efficientvit":
        return "efficientvit_b0"
    if branch == "pvt":
        return "pvt_v2_b0"
    return branch


class TimmFeatureBranch(nn.Module):
    """Four-scale feature branch backed by timm features_only models."""

    def __init__(self, model_name, target_channels, pretrained=True, in_chans=4, out_indices=None):
        super().__init__()
        self.model_name = model_name
        out_indices = _as_tuple(out_indices) or _default_out_indices(model_name)
        try:
            self.encoder = timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                in_chans=in_chans,
                features_only=True,
                out_indices=out_indices,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create timm features_only model {model_name!r}. "
                "Check the exact timm name on the server with "
                "`python3 - <<'PY'\\nimport timm\\nprint(timm.list_models('*keyword*'))\\nPY`, "
                "then update cnn_model/vit_model in the ablation config."
            ) from exc

        channels = list(self.encoder.feature_info.channels())
        if len(channels) != 4:
            raise ValueError(
                f"{model_name!r} returned {len(channels)} feature levels, expected 4. "
                "Set *_out_indices in the config to pick four levels."
            )
        self.adapters = nn.ModuleList(
            [_make_projection(ch, out_ch) for ch, out_ch in zip(channels, target_channels)]
        )

    def forward(self, x):
        feats = self.encoder(x)
        return [adapter(feat.contiguous()) for adapter, feat in zip(self.adapters, feats)]


class TPViTFeatureBranch(nn.Module):
    def __init__(self, dropout=0.0, **kwargs):
        super().__init__()
        self.tpvit = TPViTBranch(
            in_ch=4,
            embed_dim=int(kwargs.get("tpvit_embed_dim", 64)),
            tp_size=int(kwargs.get("tpvit_size", 128)),
            fov_deg=float(kwargs.get("tpvit_fov_deg", 90)),
            tp_rows=int(kwargs.get("tpvit_rows", 4)),
            tp_cols=int(kwargs.get("tpvit_cols", 8)),
            patch=int(kwargs.get("tpvit_patch", 16)),
            depth=int(kwargs.get("tpvit_depth", 4)),
            n_heads=int(kwargs.get("tpvit_heads", 4)),
            mlp_ratio=int(kwargs.get("tpvit_mlp_ratio", 4)),
            dropout=float(dropout),
        )

    def forward(self, x):
        feats = self.tpvit(x)
        return [
            feats["conv1"].contiguous(),
            feats["conv2"].contiguous(),
            feats["conv3"].contiguous(),
            feats["conv4"].contiguous(),
        ]


class SingleBranchAdapter(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.proj(x)


class AddConvFusion(nn.Module):
    def __init__(self, cnn_ch, vit_ch, out_ch, dropout=0.0):
        super().__init__()
        self.cnn_proj = _make_projection(cnn_ch, out_ch)
        self.vit_proj = _make_projection(vit_ch, out_ch)
        self.out = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, cnn_feat, vit_feat):
        vit_feat = _resize_like(vit_feat, cnn_feat)
        return self.out(self.cnn_proj(cnn_feat) + self.vit_proj(vit_feat))


class CatConvFusion(nn.Module):
    def __init__(self, cnn_ch, vit_ch, out_ch, dropout=0.0):
        super().__init__()
        self.cnn_proj = _make_projection(cnn_ch, out_ch)
        self.vit_proj = _make_projection(vit_ch, out_ch)
        self.out = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, cnn_feat, vit_feat):
        vit_feat = _resize_like(vit_feat, cnn_feat)
        return self.out(torch.cat([self.cnn_proj(cnn_feat), self.vit_proj(vit_feat)], dim=1))


class WrappedBiFusion(nn.Module):
    def __init__(self, cnn_ch, vit_ch, out_ch, gated=False, dropout=0.0):
        super().__init__()
        r_2 = 4 if vit_ch >= 512 else 2
        fusion_cls = GatedBiFusion_block if gated else BiFusion_block
        self.fusion = fusion_cls(cnn_ch, vit_ch, r_2=r_2, ch_int=out_ch, ch_out=out_ch, drop_rate=float(dropout))

    def forward(self, cnn_feat, vit_feat):
        vit_feat = _resize_like(vit_feat, cnn_feat)
        return self.fusion(cnn_feat, vit_feat)


class UniFuseStyleFusion(nn.Module):
    """Lightweight UniFuse-style gated fusion, adapted for this codebase."""

    def __init__(self, cnn_ch, vit_ch, out_ch, dropout=0.0):
        super().__init__()
        self.cnn_proj = _make_projection(cnn_ch, out_ch)
        self.vit_proj = _make_projection(vit_ch, out_ch)
        hidden = max(out_ch // 4, 16)
        self.gate = nn.Sequential(
            nn.Conv2d(out_ch * 2, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, cnn_feat, vit_feat):
        vit_feat = _resize_like(vit_feat, cnn_feat)
        cnn_feat = self.cnn_proj(cnn_feat)
        vit_feat = self.vit_proj(vit_feat)
        gate = self.gate(torch.cat([cnn_feat, vit_feat], dim=1))
        return self.out(gate * cnn_feat + (1.0 - gate) * vit_feat)


class DistortionAwareFusion(nn.Module):
    """ERP latitude-aware fusion plug-in for ablation, not a full DA-Pano model."""

    def __init__(self, cnn_ch, vit_ch, out_ch, dropout=0.0):
        super().__init__()
        self.cnn_proj = _make_projection(cnn_ch, out_ch)
        self.vit_proj = _make_projection(vit_ch, out_ch)
        self.gate = nn.Sequential(
            nn.Conv2d(out_ch * 2 + 1, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )

    def forward(self, cnn_feat, vit_feat):
        vit_feat = _resize_like(vit_feat, cnn_feat)
        cnn_feat = self.cnn_proj(cnn_feat)
        vit_feat = self.vit_proj(vit_feat)
        b, _, h, w = cnn_feat.shape
        latitude = create_weight_map(h, w, cnn_feat.device, cnn_feat.dtype).expand(b, -1, -1, -1)
        gate = self.gate(torch.cat([cnn_feat, vit_feat, latitude], dim=1))
        return self.out(gate * cnn_feat + (1.0 - gate) * vit_feat)


def _make_fusion(kind, cnn_ch, vit_ch, out_ch, dropout):
    kind = str(kind).lower()
    if kind in {"ours", "gated_bifuse", "gated_bifusion"}:
        return WrappedBiFusion(cnn_ch, vit_ch, out_ch, gated=True, dropout=dropout)
    if kind in {"bifuse", "bifusion"}:
        return WrappedBiFusion(cnn_ch, vit_ch, out_ch, gated=False, dropout=dropout)
    if kind in {"add_conv", "add"}:
        return AddConvFusion(cnn_ch, vit_ch, out_ch, dropout=dropout)
    if kind in {"cat_conv", "concat_conv", "concat"}:
        return CatConvFusion(cnn_ch, vit_ch, out_ch, dropout=dropout)
    if kind in {"unifuse", "unifuse_style"}:
        return UniFuseStyleFusion(cnn_ch, vit_ch, out_ch, dropout=dropout)
    if kind in {"distortion_aware", "distortion", "da"}:
        return DistortionAwareFusion(cnn_ch, vit_ch, out_ch, dropout=dropout)
    raise ValueError(f"Unsupported fusion_type={kind!r}")


def _resolve_decoder_attention(decoder_attention, rotation, spherical_decay):
    name = str(decoder_attention or "spherical_decay").lower()
    if name in {"window_mhsa", "mhsa", "plain"}:
        return False, False
    if name in {"swt", "psi", "pano_window", "spherical_window"}:
        return True, False
    if name in {"spherical_decay", "ours", "distortion_aware", "latitude_decay"}:
        return True, True
    return bool(rotation), bool(spherical_decay)


@register("ablation_hybrid_panocrf")
class AblationHybridPanoCRF(nn.Module):
    """Configurable PanoCRF variant for controlled ablation experiments."""

    def __init__(
        self,
        img_size=128,
        in_chans=3,
        crf_depth=2,
        rotation=True,
        localconv=True,
        interact=True,
        ffn_type="mlp",
        dropout=0.0,
        max_depth=10.0,
        cnn_branch="convnext",
        cnn_model=None,
        cnn_pretrained=True,
        cnn_out_indices=None,
        vit_branch="vit",
        vit_model=None,
        vit_pretrained=True,
        vit_out_indices=None,
        fusion_type="ours",
        decoder_attention="spherical_decay",
        spherical_decay=True,
        spherical_decay_layers=None,
        spherical_decay_renorm=False,
        **kwargs,
    ):
        super().__init__()
        self.max_depth = float(max_depth)
        self.dropout = float(dropout)
        self.cnn_enabled = not _is_disabled(cnn_branch)
        self.vit_enabled = not _is_disabled(vit_branch)
        if not self.cnn_enabled and not self.vit_enabled:
            raise ValueError("At least one of cnn_branch or vit_branch must be enabled.")

        self.cnn_branch = str(cnn_branch).lower()
        self.vit_branch = str(vit_branch).lower()
        self.fusion_type = str(fusion_type).lower()
        self.spherical_decay_layers = tuple(spherical_decay_layers or ["layer3", "layer2", "layer1", "layer0"])
        rotation, spherical_decay = _resolve_decoder_attention(decoder_attention, rotation, spherical_decay)

        if self.cnn_enabled:
            cnn_model = cnn_model or _default_cnn_model(cnn_branch)
            print(f"=> Ablation CNN branch: {cnn_model}")
            self.cnn_encoder = TimmFeatureBranch(
                cnn_model,
                CNN_TARGET_CHANNELS,
                pretrained=cnn_pretrained,
                in_chans=4,
                out_indices=cnn_out_indices,
            )
        else:
            self.cnn_encoder = None

        if self.vit_enabled:
            vit_model = vit_model or _default_vit_model(vit_branch)
            if str(vit_model).lower() == "tpvit" or self.vit_branch in {"vit", "tpvit", "ours"}:
                print("=> Ablation transformer branch: TPViTBranch")
                self.vit_encoder = TPViTFeatureBranch(dropout=self.dropout, **kwargs)
            else:
                print(f"=> Ablation transformer branch: {vit_model}")
                self.vit_encoder = TimmFeatureBranch(
                    vit_model,
                    VIT_TARGET_CHANNELS,
                    pretrained=vit_pretrained,
                    in_chans=4,
                    out_indices=vit_out_indices,
                )
        else:
            self.vit_encoder = None

        if self.cnn_enabled and self.vit_enabled:
            self.fusions = nn.ModuleList(
                [
                    _make_fusion(self.fusion_type, cnn_ch, vit_ch, out_ch, self.dropout)
                    for cnn_ch, vit_ch, out_ch in zip(CNN_TARGET_CHANNELS, VIT_TARGET_CHANNELS, FUSED_CHANNELS)
                ]
            )
        elif self.cnn_enabled:
            self.single_adapters = nn.ModuleList(
                [SingleBranchAdapter(in_ch, out_ch, self.dropout) for in_ch, out_ch in zip(CNN_TARGET_CHANNELS, FUSED_CHANNELS)]
            )
        else:
            self.single_adapters = nn.ModuleList(
                [SingleBranchAdapter(in_ch, out_ch, self.dropout) for in_ch, out_ch in zip(VIT_TARGET_CHANNELS, FUSED_CHANNELS)]
            )

        self.conv_adapter = nn.Conv2d(FUSED_CHANNELS[3], CRF_DIMS[3], kernel_size=1, stride=1, padding=0)
        self.up_3 = Up(FUSED_CHANNELS[2] + CRF_DIMS[3], CRF_DIMS[2])
        self.up_2 = Up(FUSED_CHANNELS[1] + CRF_DIMS[2], CRF_DIMS[1])
        self.up_1 = Up(FUSED_CHANNELS[0] + CRF_DIMS[1], CRF_DIMS[0])

        def use_spherical_decay(layer_name):
            return bool(spherical_decay) and layer_name in self.spherical_decay_layers

        win = 4
        self.layer_3 = PanoLayer(
            embed_dim=CRF_DIMS[3], window_size=win, num_heads=64, depth=crf_depth,
            rotation=rotation, localconv=localconv, interact=interact, ffn_type=ffn_type,
            drop=self.dropout, attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer3"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.layer_2 = PanoLayer(
            embed_dim=CRF_DIMS[2], window_size=win, num_heads=32, depth=crf_depth,
            rotation=rotation, localconv=localconv, interact=interact, ffn_type=ffn_type,
            drop=self.dropout, attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer2"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.layer_1 = PanoLayer(
            embed_dim=CRF_DIMS[1], window_size=win, num_heads=16, depth=crf_depth,
            rotation=rotation, localconv=localconv, interact=interact, ffn_type=ffn_type,
            drop=self.dropout, attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer1"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.layer_0 = PanoLayer(
            embed_dim=CRF_DIMS[0], window_size=win, num_heads=8, depth=crf_depth,
            rotation=rotation, localconv=localconv, interact=interact, ffn_type=ffn_type,
            drop=self.dropout, attn_drop=self.dropout,
            spherical_decay=use_spherical_decay("layer0"),
            spherical_decay_renorm=spherical_decay_renorm,
        )
        self.disp_head = DispHead(input_dim=CRF_DIMS[0])

    def _fuse_features(self, cnn_feats, vit_feats):
        if self.cnn_enabled and self.vit_enabled:
            return [fusion(cnn, vit) for fusion, cnn, vit in zip(self.fusions, cnn_feats, vit_feats)]
        feats = cnn_feats if self.cnn_enabled else vit_feats
        return [adapter(feat) for adapter, feat in zip(self.single_adapters, feats)]

    def forward(self, x, others=None):
        x = x.float()
        b, _, h, w = x.shape
        weight_map = create_weight_map(h, w, x.device, x.dtype).expand(b, -1, -1, -1)
        rgbw = torch.cat([x, weight_map], dim=1)

        cnn_feats = self.cnn_encoder(rgbw) if self.cnn_enabled else None
        vit_feats = self.vit_encoder(rgbw) if self.vit_enabled else None
        fused = self._fuse_features(cnn_feats, vit_feats)

        x3 = self.conv_adapter(fused[3])
        e3 = self.layer_3(x3)

        f2 = self.up_3(e3, fused[2])
        e2 = self.layer_2(f2)

        f1 = self.up_2(e2, fused[1])
        e1 = self.layer_1(f1)

        f0 = self.up_1(e1, fused[0])
        e0 = self.layer_0(f0)

        d, d_low = self.disp_head(e0, scale=4, return_lowres=True)
        depth = d * self.max_depth
        return {"pred_depth": depth.float(), "pred_disp_low": d_low.float()}
