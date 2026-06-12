import torch
from networks.CRF_pano import HybridPanoCRF
from thop import profile, clever_format
import copy


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print("=> 初始化 HybridPanoCRF 模型...")
    # 使用你训练时的典型配置
    model = HybridPanoCRF(
        max_depth=10.0,
        crf_depth=2,  # 这里的层数影响参数量
        rotation=True,
        localconv=True,
        interact=True
    ).cuda()

    model.eval()

    # ==========================================
    # 1. 统计参数量 (Parameters)
    # ==========================================
    total_params = count_parameters(model)
    print(f"\n{'=' * 40}")
    print(f"📊 模型参数统计 (Parameters)")
    print(f"{'=' * 40}")
    print(f"Total Params: {total_params / 1e6:.2f} M (百万)")

    # 细分统计 (根据属性名推断)
    encoder_params = count_parameters(model.encoder)
    tpvit_params = count_parameters(model.tpvit)

    # Decoder 大概是 总数 - (ResNet + TPViT)
    # 注意：fusion模块也算在解码或连接层里
    decoder_params = total_params - encoder_params - tpvit_params

    print(f"  - ResNet Encoder: {encoder_params / 1e6:.2f} M")
    print(f"  - TPViT Branch  : {tpvit_params / 1e6:.2f} M")
    print(f"  - CRF Decoder   : {decoder_params / 1e6:.2f} M (含Fusion)")

    # ==========================================
    # 2. 统计计算量 (FLOPs) - 需要 thop 库
    # ==========================================
    print(f"\n{'=' * 40}")
    print(f"🚀 计算量统计 (FLOPs)")
    print(f"{'=' * 40}")

    # Structure3D 的输入分辨率
    H, W = 512, 1024
    print(f"Input Resolution: {H}x{W}")

    # 构造 Dummy Input
    # HybridPanoCRF forward 需要 x(rgb) 和 others(占位)
    # 但实际上内部它自己生成 w，所以只需要传 x
    input_tensor = torch.randn(1, 3, H, W).cuda()

    try:
        # thop.profile 可能会因为自定义层报错，这里做个保护
        # 注意：thop 统计的是 MACs (Multiply-Accumulate Operations)
        # 通常 1 MAC ≈ 2 FLOPs
        macs, params = profile(model, inputs=(input_tensor,), verbose=False)

        macs_formatted, params_formatted = clever_format([macs, params], "%.3f")

        print(f"MACs (计算量): {macs_formatted}")
        print(f"Params (参数): {params_formatted}")
        print(f"GFLOPs (估算): {macs / 1e9 * 2:.2f} G")

    except Exception as e:
        print(f"❌ thop 计算失败 (可能是某些自定义层不支持): {e}")
        print("提示: 请确保已安装 thop: pip install thop")


if __name__ == "__main__":
    main()