import torch
import torch.nn as nn
from argparse import Namespace
import timm

from .pano_model import Panoformer, GatedBiFusion_block, TPViTBranch
from .panocrf import Up, DispHead
from .pano_layers import PanoLayer
from .models import register


def create_weight_map(h, w, device, dtype=torch.float32):
    """Create ERP latitude weight map with pixel-center sampling.

    Returns shape [1, 1, H, W].
    """
    row_idx = torch.arange(h, device=device, dtype=dtype)
    lat = (torch.pi / 2.0) - (torch.pi * (row_idx + 0.5) / h)
    weight = torch.cos(lat).clamp_min(0.0)
    return weight.view(1, 1, h, 1).expand(1, 1, h, w)


@register('hybrid_panocrf')
class HybridPanoCRF(nn.Module):
    def __init__(self,
                 img_size=128, in_chans=3,
                 depths=[2, 2, 2, 2, 2, 2, 2, 2, 2],
                 crf_depth=2, rotation=True, localconv=True, interact=True,
                 spherical_decay=False,
                 spherical_decay_layers=None,
                 spherical_decay_renorm=False,
                 dropout=0.0,
                 max_depth=10.0,
                 **kwargs):
        super().__init__()

        self.max_depth = max_depth
        self.dropout = float(dropout)
        self.spherical_decay = bool(spherical_decay)
        self.spherical_decay_layers = tuple(spherical_decay_layers or ["layer3", "layer2", "layer1", "layer0"])

        def use_spherical_decay(layer_name):
            return bool(spherical_decay) and layer_name in self.spherical_decay_layers

        print("=> Loading ConvNeXt-V2-Tiny from timm...")
        self.encoder = timm.create_model(
            'convnextv2_tiny',
            pretrained=True,
            in_chans=4,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )

        self.fusion0 = GatedBiFusion_block(ch_1=768, ch_2=512, r_2=4, ch_int=512, ch_out=512, drop_rate=self.dropout)
        self.fusion1 = GatedBiFusion_block(ch_1=384, ch_2=256, r_2=2, ch_int=256, ch_out=256, drop_rate=self.dropout)
        self.fusion2 = GatedBiFusion_block(ch_1=192, ch_2=128, r_2=2, ch_int=128, ch_out=128, drop_rate=self.dropout)
        self.fusion3 = GatedBiFusion_block(ch_1=96, ch_2=64, r_2=2, ch_int=64, ch_out=64, drop_rate=self.dropout)

        self.tpvit = TPViTBranch(
            in_ch=4, embed_dim=64, tp_size=128, fov_deg=90,
            tp_rows=4, tp_cols=8, patch=16, depth=4, n_heads=4, mlp_ratio=4,
            dropout=self.dropout)

        crf_dims = [128, 256, 512, 1024]
        win = 4
        self.conv_adapter = nn.Conv2d(512, crf_dims[3], kernel_size=1, stride=1, padding=0)
        self.up_3 = Up(256 + crf_dims[3], crf_dims[2])
        self.up_2 = Up(128 + crf_dims[2], crf_dims[1])
        self.up_1 = Up(64 + crf_dims[1], crf_dims[0])
        self.layer_3 = PanoLayer(embed_dim=crf_dims[3], window_size=win, num_heads=64, depth=crf_depth,
                                 rotation=rotation, localconv=localconv, interact=interact,
                                 drop=self.dropout, attn_drop=self.dropout,
                                 spherical_decay=use_spherical_decay("layer3"),
                                 spherical_decay_renorm=spherical_decay_renorm)
        self.layer_2 = PanoLayer(embed_dim=crf_dims[2], window_size=win, num_heads=32, depth=crf_depth,
                                 rotation=rotation, localconv=localconv, interact=interact,
                                 drop=self.dropout, attn_drop=self.dropout,
                                 spherical_decay=use_spherical_decay("layer2"),
                                 spherical_decay_renorm=spherical_decay_renorm)
        self.layer_1 = PanoLayer(embed_dim=crf_dims[1], window_size=win, num_heads=16, depth=crf_depth,
                                 rotation=rotation, localconv=localconv, interact=interact,
                                 drop=self.dropout, attn_drop=self.dropout,
                                 spherical_decay=use_spherical_decay("layer1"),
                                 spherical_decay_renorm=spherical_decay_renorm)
        self.layer_0 = PanoLayer(embed_dim=crf_dims[0], window_size=win, num_heads=8, depth=crf_depth,
                                 rotation=rotation, localconv=localconv, interact=interact,
                                 drop=self.dropout, attn_drop=self.dropout,
                                 spherical_decay=use_spherical_decay("layer0"),
                                 spherical_decay_renorm=spherical_decay_renorm)
        self.disp_head = DispHead(input_dim=crf_dims[0])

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

        d, d_low = self.disp_head(e0, scale=4, return_lowres=True)
        depth = d * self.max_depth

        return {"pred_depth": depth.float(), "pred_disp_low": d_low.float()}
