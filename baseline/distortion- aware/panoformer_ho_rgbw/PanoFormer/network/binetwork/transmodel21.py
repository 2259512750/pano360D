#双分支， 空间和通道注意力， 运行holicity的效果很棒。
#加入weight，直接输入。
#没有跳跃连接

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn import Conv2d
from einops.layers.torch import Rearrange
import math
import numpy as np
import time
from torch import einsum
from PanoFormer.network.PSA import *

from PanoFormer.network.equisamplingpoint import genSamplingPattern
from PanoFormer.network.layers import Conv3x3, ConvBlock, upsample
# from PanoFormer.network.resnet import *
from PanoFormer.network.resnet_rgbw import *
from collections import OrderedDict


class StripPooling(nn.Module):
    """
    Reference:
    """

    def __init__(self, in_channels):
        super(StripPooling, self).__init__()
        # self.pool1 = nn.AdaptiveAvgPool2d(pool_size[0])
        # self.pool2 = nn.AdaptiveAvgPool2d(pool_size[1])
        self.pool1 = nn.AdaptiveAvgPool2d((1, None))
        self.pool2 = nn.AdaptiveAvgPool2d((None, 1))

        self.conv1 = nn.Conv2d(in_channels, in_channels, (1, 3), 1, (0, 1), bias=False)
        self.conv2 = nn.Conv2d(in_channels, in_channels, (3, 1), 1, (1, 0), bias=False)
        self.conv3 = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.ac = nn.Sigmoid()
        # bilinear interpolate options

    def forward(self, x):
        _, _, h, w = x.size()
        x1 = F.interpolate(self.conv1(self.pool1(x)), (h, w), mode="bilinear", align_corners=False)
        x2 = F.interpolate(self.conv2(self.pool2(x)), (h, w), mode="bilinear", align_corners=False)
        out = self.conv3(x1 + x2)
        out_att = self.ac(out)
        return out_att


#########################################
class PosCNN(nn.Module):
    def __init__(self, in_chans, embed_dim=768, s=1):
        super(PosCNN, self).__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_chans, embed_dim, 3, s, 1, bias=True, groups=embed_dim))
        self.s = s

    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        H = H or int(math.sqrt(N))
        W = W or int(math.sqrt(N))
        feat_token = x
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        if self.s == 1:
            x = self.proj(cnn_feat) + cnn_feat
        else:
            x = self.proj(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return x

    def no_weight_decay(self):
        return ['proj.%d.weight' % i for i in range(4)]


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):  # x: [B, N, C]
        x = torch.transpose(x, 1, 2)  # [B, C, N]
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        x = x * y.expand_as(x)
        x = torch.transpose(x, 1, 2)  # [B, N, C]
        return x


class SepConv2d(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1, act_layer=nn.ReLU):
        super(SepConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels,
                                   in_channels,
                                   kernel_size=kernel_size,
                                   stride=stride,
                                   padding=padding,
                                   dilation=dilation,
                                   groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.act_layer = act_layer() if act_layer is not None else nn.Identity()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.act_layer(x)
        x = self.pointwise(x)
        return x


#########################################
########### feed-forward network #############
class LeFF(nn.Module):
    def __init__(self, dim=32, hidden_dim=128, act_layer=nn.GELU, drop=0., flag=0):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim),
                                     act_layer())
        self.dwconv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, groups=hidden_dim, kernel_size=3, stride=1, padding=0),
            act_layer())
        # self.hw = StripPooling(hidden_dim)
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(self, x, H, W):
        # bs x hw x c
        bs, hw, c = x.size()
        hh = H

        x = self.linear1(x)

        # spatial restore
        x = rearrange(x, ' b (h w) (c) -> b c h w ', h=hh, w=hh * 2)
        # bs,hidden_dim,32x32
        # att = self.hw(x)

        x = F.pad(x, (1, 1, 0, 0), mode='circular')  # width
        x = F.pad(x, (0, 0, 1, 1))

        x = self.dwconv(x)

        # x = x * att

        # x = self.active(x)

        # flaten
        x = rearrange(x, ' b c h w -> b (h w) c', h=hh, w=hh * 2)

        x = self.linear2(x)

        return x


#########################################
# Downsample Block
class Downsample(nn.Module):
    def __init__(self, in_channel, out_channel, input_resolution=None):
        super(Downsample, self).__init__()
        self.input_resolution = input_resolution
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=4, stride=2, padding=0),

        )

    def forward(self, x):
        B, L, C = x.shape
        # import pdb;pdb.set_trace()
        H, W = self.input_resolution
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x = F.pad(x, (1, 1, 0, 0), mode='circular')  # width
        x = F.pad(x, (0, 0, 1, 1))
        out = self.conv(x).flatten(2).transpose(1, 2).contiguous()  # B H*W C
        return out


# Upsample Block
class Upsample(nn.Module):
    def __init__(self, in_channel, out_channel, input_resolution=None):
        super(Upsample, self).__init__()
        self.input_resolution = input_resolution
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channel, out_channel, kernel_size=2, stride=2),
        )

    def forward(self, x):
        B, L, C = x.shape
        H, W = self.input_resolution
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        out = self.deconv(x).flatten(2).transpose(1, 2).contiguous()  # B H*W C
        return out


# Input Projection
class InputProj(nn.Module):
    def __init__(self, in_channel=3, out_channel=64, kernel_size=3, stride=1, norm_layer=None, act_layer=nn.LeakyReLU):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=0),
            act_layer()
        )
        if norm_layer is not None:
            self.norm = norm_layer(out_channel)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        x = F.pad(x, (3 // 2, 3 // 2, 0, 0), mode='circular')  # width
        x = F.pad(x, (0, 0, 3 // 2, 3 // 2))
        x = self.proj(x).flatten(2).transpose(1, 2).contiguous()  # B H*W C
        if self.norm is not None:
            x = self.norm(x)
        return x


# Output Projection
class OutputProj(nn.Module):
    def __init__(self, in_channel=64, out_channel=1, kernel_size=3, stride=1, norm_layer=None, act_layer=None,
                 input_resolution=None):
        super().__init__()
        self.input_resolution = input_resolution
        self.proj = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1),
        )
        if act_layer is not None:
            self.proj.add_module(act_layer(inplace=True))
        if norm_layer is not None:
            self.norm = norm_layer(out_channel)
        else:
            self.norm = None

    def forward(self, x):
        B, L, C = x.shape
        H, W = self.input_resolution
        x = x.transpose(1, 2).view(B, C, H, W)
        x = F.interpolate(x, scale_factor=1, mode='nearest')  # for 1024*512
        # x = F.pad(x, (3 // 2, 3 // 2, 0, 0), mode='circular')  # width
        # x = F.pad(x, (0, 0, 3 // 2, 3 // 2))
        x = self.proj(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


#########################################
########### LeWinTransformer #############
class PanoformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, win_size=8, shift_size=4,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, token_projection='linear', token_mlp='leff',
                 se_layer=False, ref_point=None, flag=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.win_size = win_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.ref_point = ref_point  # generate_ref_points(self.input_resolution[1], self.input_resolution[0])
        if min(self.input_resolution) <= self.win_size:
            self.shift_size = 0
            self.win_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.win_size, "shift_size must in 0-win_size"

        self.norm1 = norm_layer(dim)

        self.dattn = PanoSelfAttention(num_heads, dim, k=9, last_feat_height=self.input_resolution[0],
                                       last_feat_width=self.input_resolution[1], scales=1, dropout=0, need_attn=False)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = LeFF(dim, mlp_hidden_dim, act_layer=act_layer, drop=drop, flag=flag)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"win_size={self.win_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def forward(self, x):
        B, L, C = x.shape
        H, W = self.input_resolution
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        # W-MSA/SW-MSA
        x = self.dattn(x, x.unsqueeze(0), self.ref_point.repeat(B, 1, 1, 1, 1))  # nW*B, win_size*win_size, C

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


########### Basic layer of Uformer ################
class BasicPanoformerLayer(nn.Module):
    def __init__(self, dim, output_dim, input_resolution, depth, num_heads, win_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0.1, norm_layer=nn.LayerNorm, use_checkpoint=False,
                 token_projection='linear', token_mlp='leff', se_layer=False, ref_point=None, flag=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        # build blocks
        self.blocks = nn.ModuleList([
            PanoformerBlock(dim=dim, input_resolution=input_resolution,
                            num_heads=num_heads, win_size=win_size,
                            shift_size=0 if (i % 2 == 0) else win_size // 2,
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias, qk_scale=qk_scale,
                            drop=drop, attn_drop=attn_drop,
                            drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                            norm_layer=norm_layer, token_projection=token_projection, token_mlp=token_mlp,
                            se_layer=se_layer, ref_point=ref_point)
            for i in range(depth)])

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x

class ChannelPool(nn.Module):
    def forward(self, x):
        max_tensor = torch.max(x, 1)[0].unsqueeze(1)
        mean_tensor = torch.mean(x, 1).unsqueeze(1)
        # print("mean", mean_tensor.shape)
        return torch.cat((max_tensor, mean_tensor), dim=1)

class Conv(nn.Module):
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True, bias=True):
        super(Conv, self).__init__()
        self.inp_dim = inp_dim
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding=(kernel_size-1)//2, bias=bias)
        self.relu = None
        self.bn = None
        if relu:
            self.relu = nn.ReLU(inplace=True)
        if bn:
            self.bn = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        assert x.size()[1] == self.inp_dim, "{} {}".format(x.size()[1], self.inp_dim)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class Residual(nn.Module):
    def __init__(self, inp_dim, out_dim):
        super(Residual, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(inp_dim)
        self.conv1 = Conv(inp_dim, int(out_dim / 2), 1, relu=False)
        self.bn2 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv2 = Conv(int(out_dim / 2), int(out_dim / 2), 3, relu=False)
        self.bn3 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv3 = Conv(int(out_dim / 2), out_dim, 1, relu=False)
        self.skip_layer = Conv(inp_dim, out_dim, 1, relu=False)
        if inp_dim == out_dim:
            self.need_skip = False
        else:
            self.need_skip = True

    def forward(self, x):

        if self.need_skip:
            residual = self.skip_layer(x)
        else:
            residual = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)
        out += residual
        return out

class BiFusion_block(nn.Module):
    def __init__(self, ch_1, ch_2, r_2, ch_int, ch_out, drop_rate=0.):
        super(BiFusion_block, self).__init__()

        # channel attention for F_g, use SE Block
        self.fc1 = nn.Conv2d(ch_2, ch_2 // r_2, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(ch_2 // r_2, ch_2, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

        # spatial attention for F_l
        self.compress = ChannelPool()
        self.spatial = Conv(2, 1, 7, bn=True, relu=False, bias=False)

        # bi-linear modelling for both
        self.W_g = Conv(ch_1, ch_int, 1, bn=True, relu=False)
        self.W_x = Conv(ch_2, ch_int, 1, bn=True, relu=False)
        self.W = Conv(ch_int, ch_int, 3, bn=True, relu=True)

        self.relu = nn.ReLU(inplace=True)

        self.residual = Residual(ch_1 + ch_2 + ch_int, ch_out)

        self.dropout = nn.Dropout2d(drop_rate)
        self.drop_rate = drop_rate

    def forward(self, g, x):

        # bilinear pooling
        W_g = self.W_g(g)
        W_x = self.W_x(x)
        bp = self.W(W_g * W_x)
        # spatial attention for cnn branch
        g_in = g
        g = self.compress(g)
        g = self.spatial(g)
        g = self.sigmoid(g) * g_in
        # channel attetion for transformer branch
        x_in = x
        x = x.mean((2, 3), keepdim=True)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x) * x_in

        # print(torch.cat([g, x, bp], 1).shape)
        fuse = self.residual(torch.cat([g, x, bp], 1))

        if self.drop_rate > 0:
            return self.dropout(fuse)
        else:
            return fuse


########### Uformer ################
class Panoformer(nn.Module):
    def __init__(self, img_size=128, in_chans=3,
                 embed_dim=32, depths=[2, 2, 2, 2, 2, 2, 2, 2, 2], num_heads=[1, 2, 4, 8, 16, 16, 8, 4, 2],
                 win_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, token_projection='linear', token_mlp='leff', se_layer=False,
                 dowsample=Downsample, upsample=Upsample, **kwargs):
        super().__init__()


        #注意力机制和融合模块。
        self.fusion0 = BiFusion_block(ch_1=2048, ch_2=512, r_2=4, ch_int=512, ch_out=512, drop_rate=0.).cuda()
        self.fusion1 = BiFusion_block(ch_1=1024, ch_2=256, r_2=2, ch_int=256, ch_out=256, drop_rate=0.).cuda()
        self.fusion2 = BiFusion_block(ch_1=512, ch_2=128, r_2=2, ch_int=128, ch_out=128, drop_rate=0.).cuda()
        self.fusion3 = BiFusion_block(ch_1=256, ch_2=64, r_2=2, ch_int=64, ch_out=64, drop_rate=0.).cuda()
        self.fusion4 = BiFusion_block(ch_1=64, ch_2=32, r_2=2, ch_int=32, ch_out=32, drop_rate=0.).cuda()
        num_layer = 50
        pretrained = False
        self.maxdepth = 80
        self.sigmoid = nn.Sigmoid()
        encoder = {18: resnet18,
                   34: resnet34,
                   50: resnet50,
                   101: resnet101,
                   152: resnet152}

        self.encoder = encoder[num_layer](pretrained).cuda()

        self.num_ch_enc = np.array([64, 64, 128, 256, 512])

        # decoder
        self.num_ch_dnc = np.array([16, 32, 64, 128, 256])
        self.decoder = OrderedDict()

        self.conv0 = Conv2d(1, 1, (3, 3), 2, 1, bias=True)
        self.conv5 = Conv2d(1024, 512, (3, 3), 1, 1, bias=True)
        self.conv55 = Conv2d(1024, 512, (3, 3), 1, 1, bias=True)
        self.conv4 = Conv2d(512, 256, (3, 3), 1, 1, bias=True)
        self.conv44 = Conv2d(512, 256, (3, 3), 1, 1, bias=True)
        self.conv3 = Conv2d(256, 128, (3, 3), 1, 1, bias=True)
        self.conv33 = Conv2d(256, 128, (3, 3), 1, 1, bias=True)
        self.conv2 = Conv2d(128, 64, (3, 3), 1, 1, bias=True)
        self.conv22 = Conv2d(128, 64, (3, 3), 1, 1, bias=True)
        self.conv1 = Conv2d(96, 32, (3, 3), 1, 1, bias=True)
        self.conv11 = Conv2d(64, 32, (3, 3), 1, 1, bias=True)

        # self.conv00 = Conv2d(1, 1, (3, 3), 2, 1, bias=True)
        self.num_enc_layers = len(depths) // 2
        self.num_dec_layers = len(depths) // 2
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.mlp_ratio = mlp_ratio
        self.token_projection = token_projection
        self.mlp = token_mlp
        self.win_size = win_size
        self.ref_point256x512 = genSamplingPattern(256, 512, 3,
                                                   3).cuda()  # torch.load("network6/Equioffset256x512.pth")
        self.ref_point128x256 = genSamplingPattern(128, 256, 3,
                                                   3).cuda()  # torch.load("network6/Equioffset128x256.pth")
        self.ref_point64x128 = genSamplingPattern(64, 128, 3, 3).cuda()  # torch.load("network6/Equioffset64x128.pth")
        self.ref_point32x64 = genSamplingPattern(32, 64, 3, 3).cuda()  ##torch.load("network6/Equioffset32x64.pth")
        self.ref_point16x32 = genSamplingPattern(16, 32, 3, 3).cuda()  # torch.load("network6/Equioffset16x32.pth")
        self.ref_point8x16 = genSamplingPattern(8, 16, 3, 3).cuda()  # torch.load("network6/Equioffset16x32.pth")

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        enc_dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths[:self.num_enc_layers]))]
        conv_dpr = [drop_path_rate] * depths[4]
        dec_dpr = enc_dpr[::-1]

        # build layers

        # Input/Output
        # self.pre_block = PreprocBlock(in_channels=3, out_channels=64, kernel_size_lst=[[3, 9], [5, 11], [5, 7], [7, 7]])

        self.input_proj = InputProj(in_channel=4, out_channel=embed_dim, kernel_size=3, stride=2,
                                    act_layer=nn.GELU)  # stride = 2 for 1024*512
        self.output_proj = OutputProj(in_channel=32, out_channel=1, kernel_size=3, stride=1,
                                      input_resolution=(256, 512))

        # Encoder
        self.encoderlayer_0 = BasicPanoformerLayer(dim=embed_dim,
                                                   output_dim=embed_dim,
                                                   input_resolution=(img_size, img_size * 2),
                                                   depth=depths[0],
                                                   num_heads=num_heads[0],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=enc_dpr[int(sum(depths[:0])):int(sum(depths[:1]))],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point128x256, flag=0)
        self.dowsample_0 = dowsample(embed_dim, embed_dim * 2, input_resolution=(img_size, img_size * 2))
        self.encoderlayer_1 = BasicPanoformerLayer(dim=embed_dim * 2,
                                                   output_dim=embed_dim * 2,
                                                   input_resolution=(img_size // 2, img_size * 2 // 2),
                                                   depth=depths[1],
                                                   num_heads=num_heads[1],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=enc_dpr[sum(depths[:1]):sum(depths[:2])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point64x128, flag=0)
        self.dowsample_1 = dowsample(embed_dim * 2, embed_dim * 4, input_resolution=(img_size // 2, img_size * 2 // 2))
        self.encoderlayer_2 = BasicPanoformerLayer(dim=embed_dim * 4,
                                                   output_dim=embed_dim * 4,
                                                   input_resolution=(img_size // (2 ** 2), img_size * 2 // (2 ** 2)),
                                                   depth=depths[2],
                                                   num_heads=num_heads[2],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=enc_dpr[sum(depths[:2]):sum(depths[:3])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point32x64, flag=0)
        self.dowsample_2 = dowsample(embed_dim * 4, embed_dim * 8,
                                     input_resolution=(img_size // (2 ** 2), img_size * 2 // (2 ** 2)))
        self.encoderlayer_3 = BasicPanoformerLayer(dim=embed_dim * 8,
                                                   output_dim=embed_dim * 8,
                                                   input_resolution=(img_size // (2 ** 3), img_size * 2 // (2 ** 3)),
                                                   depth=depths[3],
                                                   num_heads=num_heads[3],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=enc_dpr[sum(depths[:3]):sum(depths[:4])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point16x32, flag=0)
        self.dowsample_3 = dowsample(embed_dim * 8, embed_dim * 16,
                                     input_resolution=(img_size // (2 ** 3), img_size * 2 // (2 ** 3)))

        # Bottleneck
        self.conv = BasicPanoformerLayer(dim=embed_dim * 16,
                                         output_dim=embed_dim * 16,
                                         input_resolution=(img_size // (2 ** 4), img_size * 2 // (2 ** 4)),
                                         depth=depths[4],
                                         num_heads=num_heads[4],
                                         win_size=win_size,
                                         mlp_ratio=self.mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                                         drop=drop_rate, attn_drop=attn_drop_rate,
                                         drop_path=conv_dpr,
                                         norm_layer=norm_layer,
                                         use_checkpoint=use_checkpoint,
                                         token_projection=token_projection, token_mlp=token_mlp, se_layer=se_layer,
                                         ref_point=self.ref_point8x16, flag=0)

        # Decoder
        self.upsample_0 = upsample(512, embed_dim * 8,
                                   input_resolution=(8, 16))
        self.decoderlayer_0 = BasicPanoformerLayer(dim=embed_dim * 8,
                                                   output_dim=embed_dim * 16,
                                                   input_resolution=(16, 32),
                                                   depth=depths[5],
                                                   num_heads=num_heads[5],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=dec_dpr[:depths[5]],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point16x32, flag=1)
        self.upsample_1 = upsample(512, 128,
                                   input_resolution=(16, 32))
        self.decoderlayer_1 = BasicPanoformerLayer(dim=128,
                                                   output_dim=embed_dim * 8,
                                                   input_resolution=(32, 64),
                                                   depth=depths[6],
                                                   num_heads=num_heads[6],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=dec_dpr[sum(depths[5:6]):sum(depths[5:7])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point32x64, flag=1)
        self.upsample_2 = upsample(256, 64,
                                   input_resolution=(32, 64))
        self.decoderlayer_2 = BasicPanoformerLayer(dim=64,
                                                   output_dim=embed_dim * 4,
                                                   input_resolution=(64, 128),
                                                   depth=depths[7],
                                                   num_heads=num_heads[7],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=dec_dpr[sum(depths[5:7]):sum(depths[5:8])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point64x128, flag=1)
        self.upsample_3 = upsample(128, 32, input_resolution=(64, 128))
        self.decoderlayer_3 = BasicPanoformerLayer(dim=32,
                                                   output_dim=embed_dim * 2,
                                                   input_resolution=(128, 256),
                                                   depth=depths[8],
                                                   num_heads=num_heads[8],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=dec_dpr[sum(depths[5:8]):sum(depths[5:9])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point128x256, flag=1)
        self.upsample_4 = upsample(64, 32, input_resolution=(128, 256))
        self.decoderlayer_4 = BasicPanoformerLayer(dim=32,
                                                   output_dim=embed_dim * 2,
                                                   input_resolution=(256, 512),
                                                   depth=depths[8],
                                                   num_heads=num_heads[8],
                                                   win_size=win_size,
                                                   mlp_ratio=self.mlp_ratio,
                                                   qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                   drop=drop_rate, attn_drop=attn_drop_rate,
                                                   drop_path=dec_dpr[sum(depths[5:8]):sum(depths[5:9])],
                                                   norm_layer=norm_layer,
                                                   use_checkpoint=use_checkpoint,
                                                   token_projection=token_projection, token_mlp=token_mlp,
                                                   se_layer=se_layer, ref_point=self.ref_point256x512, flag=1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, token_projection={self.token_projection}, token_mlp={self.mlp},win_size={self.win_size}"

    def forward(self, x, w):

        p = 2
        if self.training:
            p = 2
        # if self.training:
        #     p = 4
        rgb = x
        rgbw = torch.cat((rgb, w), 1)
        # rgbw1 = torch.cat((rgb, w1), 1)
        f = self.encoder.conv1(rgbw).cuda()
        f = self.encoder.relu(self.encoder.bn1(f))  # 1 ,64,128,256 输出通道是64
        fc0 = f
        f = self.encoder.maxpool(f).cuda()  #
        fc1 = self.encoder.layer1(f).cuda()  # 1，64，64，128
        fc2 = self.encoder.layer2(fc1).cuda()  # 1，128，32x64
        fc3 = self.encoder.layer3(fc2).cuda()  # 1，256，16x32
        fc4 = self.encoder.layer4(fc3).cuda()  # 1，512，8x16

        y = self.input_proj(rgbw)#1, 32768, 32;  32768=128x256
        y = self.pos_drop(y)#1, 32768, 32
        # Encoder
        conv0 = self.encoderlayer_0(y)
        pool0 = self.dowsample_0(conv0)
        conv1 = self.encoderlayer_1(pool0)
        pool1 = self.dowsample_1(conv1)
        conv2 = self.encoderlayer_2(pool1)
        pool2 = self.dowsample_2(conv2)
        conv3 = self.encoderlayer_3(pool2)
        pool3 = self.dowsample_3(conv3)

        # Bottleneck
        conv4 = self.conv(pool3)#1, 128,512


        #操作4 新的融合模块
        conv4 = conv4.reshape(p, 8, 16, 512)
        conv4 = np.transpose(conv4.detach().cpu(), (0, 3, 1, 2)).cuda()
        conv3 = conv3.reshape(p, 16, 32, 256)
        conv3 = np.transpose(conv3.detach().cpu(), (0, 3, 1, 2)).cuda()
        conv2 = conv2.reshape(p, 32, 64, 128)
        conv2 = np.transpose(conv2.detach().cpu(), (0, 3, 1, 2)).cuda()
        conv1 = conv1.reshape(p, 64, 128, 64)
        conv1 = np.transpose(conv1.detach().cpu(), (0, 3, 1, 2)).cuda()
        conv0 = conv0.reshape(p, 128, 256, 32)
        conv0 = np.transpose(conv0.detach().cpu(), (0, 3, 1, 2)).cuda()

        fus0 = self.fusion0(fc4, conv4)#1, 512, 8,16
        fus1 = self.fusion1(fc3, conv3)#1, 256, 16,32
        fus2 = self.fusion2(fc2, conv2)#1, 128,32,64
        fus3 = self.fusion3(fc1, conv1)#1,64,64,128
        fus4 = self.fusion4(fc0, conv0)#1,32,128,256

        #解码
        fus00 = fus0.reshape(p, 512, 128)
        fus00 = np.transpose(fus00.detach().cpu(), (0,2,1)).cuda()

        d0 = self.upsample_0(fus00)
        d0 = self.decoderlayer_0(d0)

        fus11 = fus1.reshape(p, 256, 512)
        fus11 = np.transpose(fus11.detach().cpu(), (0, 2, 1)).cuda()
        d1 = torch.cat((d0, fus11), -1)
        d1 = self.upsample_1(d1)
        d1 = self.decoderlayer_1(d1)

        fus21 = fus2.reshape(p, 128, 2048)
        fus21 = np.transpose(fus21.detach().cpu(), (0, 2, 1)).cuda()
        d2 = torch.cat((d1, fus21), -1)
        d2 = self.upsample_2(d2)
        d2 = self.decoderlayer_2(d2)

        fus31 = fus3.reshape(p, 64, 8192)
        fus31 = np.transpose(fus31.detach().cpu(), (0, 2, 1)).cuda()
        d3 = torch.cat((d2, fus31), -1)
        d3 = self.upsample_3(d3)
        d3 = self.decoderlayer_3(d3)

        fus41 = fus4.reshape(p, 32, 32768)
        fus41 = np.transpose(fus41.detach().cpu(), (0, 2, 1)).cuda()
        d4 = torch.cat((d3, fus41), -1)
        d4 = self.upsample_4(d4)
        d4 = self.decoderlayer_4(d4)

        # # 操作2 两分支进行空间注意力融合
        # con41 = conv4.reshape(p, 8, 16, 512)
        # con41 = np.transpose(con41.detach().cpu(), (0, 3, 1, 2)).cuda()
        # concat = torch.cat([fc4, con41], dim=1)
        # x5 = self.conv5(concat)
        # maxpool = nn.AdaptiveMaxPool2d((16, 32))
        # max = maxpool(x5)
        # avgpool = nn.AdaptiveAvgPool2d((16, 32))
        # avg = avgpool(x5)
        # result = torch.cat([max, avg], 1)
        # out = self.conv55(result)
        # out1 = self.sigmoid(out)#1, 256, 16, 32
        # out1 = out1.reshape(p, 512, 512)
        # out1 = np.transpose(out1.detach().cpu(), (0, 2, 1)).cuda()
        #
        # #操作3，每个编码特征都进行空间注意力融合。
        # con31 = conv3.reshape(p, 16, 32, 256)
        # con31 = np.transpose(con31.detach().cpu(), (0, 3, 1, 2)).cuda()
        # concat = torch.cat([fc3, con31], dim=1)
        # x5 = self.conv4(concat)
        # maxpool = nn.AdaptiveMaxPool2d((32, 64))
        # max = maxpool(x5)
        # avgpool = nn.AdaptiveAvgPool2d((32, 64))
        # avg = avgpool(x5)
        # result = torch.cat([max, avg], 1)
        # out = self.conv44(result)
        # out2 = self.sigmoid(out)
        # out2 = out2.reshape(p, 256, 2048)
        # out2 = np.transpose(out2.detach().cpu(), (0, 2, 1)).cuda()
        #
        # con21 = conv2.reshape(p, 32, 64, 128)
        # con21 = np.transpose(con21.detach().cpu(), (0, 3, 1, 2)).cuda()
        # concat = torch.cat([fc2, con21], dim=1)
        # x5 = self.conv3(concat)
        # maxpool = nn.AdaptiveMaxPool2d((64, 128))
        # max = maxpool(x5)
        # avgpool = nn.AdaptiveAvgPool2d((64, 128))
        # avg = avgpool(x5)
        # result = torch.cat([max, avg], 1)
        # out = self.conv33(result)
        # out3 = self.sigmoid(out)
        # out3 = out3.reshape(p, 128, 8192)
        # out3 = np.transpose(out3.detach().cpu(), (0, 2, 1)).cuda()
        #
        # con11 = conv1.reshape(p, 64, 128, 64)
        # con11 = np.transpose(con11.detach().cpu(), (0, 3, 1, 2)).cuda()
        # concat = torch.cat([fc1, con11], dim=1)
        # x5 = self.conv2(concat)
        # maxpool = nn.AdaptiveMaxPool2d((128, 256))
        # max = maxpool(x5)
        # avgpool = nn.AdaptiveAvgPool2d((128, 256))
        # avg = avgpool(x5)
        # result = torch.cat([max, avg], 1)
        # out = self.conv22(result)
        # out4 = self.sigmoid(out)
        # out4 = out4.reshape(p, 64, 32768)
        # out4 = np.transpose(out4.detach().cpu(), (0, 2, 1)).cuda()
        #
        # con01 = conv0.reshape(p, 128, 256, 32)
        # con01 = np.transpose(con01.detach().cpu(), (0, 3, 1, 2)).cuda()
        # concat = torch.cat([fc0, con01], dim=1)
        # x5 = self.conv1(concat)
        # maxpool = nn.AdaptiveMaxPool2d((256, 512))
        # max = maxpool(x5)
        # avgpool = nn.AdaptiveAvgPool2d((256, 512))
        # avg = avgpool(x5)
        # result = torch.cat([max, avg], 1)
        # out = self.conv11(result)
        # out5 = self.sigmoid(out)
        # out5 = out5.reshape(p, 32, 131072)
        # out5 = np.transpose(out5.detach().cpu(), (0, 2, 1)).cuda()

        #解码
        # up0 = self.upsample_0(out1)
        # deconv0 = torch.cat([up0, out2, ], -1)
        # deconv0 = self.decoderlayer_0(deconv0)  # 1, 512, 768
        # # tensor0 = self.conv0(tensor)#
        # # tensor1 = self.conv0(tensor0)
        # # tensor2 = self.conv0(tensor1)#1 128
        # # tensor3 = self.conv0(tensor2)
        # # tensor4 = self.conv0(tensor3)
        # # # # print(tensor.shape)
        # # tensor4 = tensor4.reshape(p, 1, -1)
        # # tensor4 = np.transpose(tensor4.detach().cpu(), (0, 2, 1)).cuda()
        # # tensor3 = tensor3.reshape(p, 1, -1)
        # # tensor3 = np.transpose(tensor3.detach().cpu(), (0, 2, 1)).cuda()
        # # tensor2 = tensor2.reshape(p, 1, -1)
        # # tensor2 = np.transpose(tensor2.detach().cpu(), (0, 2, 1)).cuda()
        # # tensor1 = tensor1.reshape(p, 1, -1)
        # # tensor1 = np.transpose(tensor1.detach().cpu(), (0, 2, 1)).cuda()
        # # tensor0 = tensor0.reshape(p, 1, -1)
        # # tensor0 = np.transpose(tensor0.detach().cpu(), (0, 2, 1)).cuda()
        #
        # #修改卷积特征
        #
        #
        #
        # # # Decoder
        # # fus = torch.cat((conv4, tensor4), -1)
        # # up0 = self.upsample_0(fus)
        # #
        # # # up0 = self.upsample_0(conv4)
        # # deconv0 = torch.cat([up0, conv3], -1)
        # # deconv0 = self.decoderlayer_0(deconv0)
        # #
        # # fus = torch.cat((deconv0, tensor3), -1)
        # # up1 = self.upsample_1(fus)
        # # deconv1 = torch.cat([up1, conv2], -1)
        # # deconv1 = self.decoderlayer_1(deconv1)
        # #
        # # fus = torch.cat((deconv1, tensor2), -1)
        # # up2 = self.upsample_2(fus)
        # # deconv2 = torch.cat([up2, conv1], -1)
        # # deconv2 = self.decoderlayer_2(deconv2)
        # #
        # # fus = torch.cat((deconv2, tensor1), -1)
        # # up3 = self.upsample_3(fus)
        # # deconv3 = torch.cat([up3, conv0], -1)
        # # deconv3 = self.decoderlayer_3(deconv3)
        #
        # # Decoder
        #
        # up1 = self.upsample_1(deconv0)
        # deconv1 = torch.cat([up1, out3], -1)
        # deconv1 = self.decoderlayer_1(deconv1)
        #
        # up2 = self.upsample_2(deconv1)
        # deconv2 = torch.cat([up2, out4], -1)
        # deconv2 = self.decoderlayer_2(deconv2)
        #
        # up3 = self.upsample_3(deconv2)
        # deconv3 = torch.cat([up3, out5], -1)
        # deconv3 = self.decoderlayer_3(deconv3)

        # Output Projection
        # fus = torch.cat((deconv3, tensor0), -1)

        y = self.output_proj(d4)
        outputs = {}
        outputs["pred_depth"] = y

        # fc4 = fc4.view(p, 512, 128)
        # fc3 = fc3.view(p, 256, 512)
        # fc2 = fc2.view(p, 128, 2048)
        # fc1 = fc1.view(p, 64, 8192)
        # fc0 = fc0.view(p, 64, 32768)
        # fc4 = np.transpose(fc4.detach().cpu(), (0, 2, 1)).cuda()
        # fc3 = np.transpose(fc3.detach().cpu(), (0, 2, 1)).cuda()
        # fc2 = np.transpose(fc2.detach().cpu(), (0, 2, 1)).cuda()
        # fc1 = np.transpose(fc1.detach().cpu(), (0, 2, 1)).cuda()
        # fc0 = np.transpose(fc0.detach().cpu(), (0, 2, 1)).cuda()
        #操作2折叠
        # out1 = out1.reshape(p, 256, 512)
        # out1 = np.transpose(out1.detach().cpu(), (0, 2, 1)).cuda()
        # # fus = torch.cat((fc4, conv4,), -1)#两分支融合1第一步
        # # up0 = self.upsample_0(fus)#第一步
        # # deconv0 = torch.cat([up0, conv3, fc3], -1)
        # deconv0 = torch.cat([out1, conv3, fc3], -1)
        # deconv0 = self.decoderlayer_0(deconv0)#1, 512, 768
        #
        #
        # up1 = self.upsample_1(deconv0)
        # deconv1 = torch.cat([up1, conv2, fc2], -1)
        # deconv1 = self.decoderlayer_1(deconv1)
        #
        # up2 = self.upsample_2(deconv1)
        # deconv2 = torch.cat([up2, conv1, fc1], -1)
        # deconv2 = self.decoderlayer_2(deconv2)
        #
        # up3 = self.upsample_3(deconv2)
        # deconv3 = torch.cat([up3, conv0, fc0], -1)
        # deconv3 = self.decoderlayer_3(deconv3)
        #
        # # Output Projection
        # # fus = torch.cat((deconv3, tensor0), -1)
        # y = self.output_proj(deconv3)
        # outputs = {}
        # outputs["pred_depth"] = y
        return y

