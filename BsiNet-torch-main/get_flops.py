import torch
from thop import profile
from bsi_mamba import BsiMamba  # 导入你的模型
from bsi_mamba_hybrid import BsiMambaHybrid
from bsi_cnnmamba import BsiMambaParallel


def get_model_complexity():
    # 强制使用显卡 (GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device}")

    # 1. 实例化你的模型，并移动到 GPU
    model = BsiMamba(num_classes=2).to(device)

    # 2. 构造虚拟张量，也必须移动到 GPU
    # 如果你的输入图片是 256x256，请把 512 改成 256
    dummy_input = torch.randn(1, 3, 512, 512).to(device)

    # 3. 计算 FLOPs 和 Params
    print("⏳ 正在计算中，由于 Mamba 结构特殊，可能需要几秒钟...")
    flops, params = profile(model, inputs=(dummy_input,))

    print("\n" + "=" * 30)
    print(f"📊 模型评估结果 (BsiMamba):")
    print(f"👉 FLOPs (计算量): {flops / 1e9:.2f} G")  # 转换为 GFLOPs
    print(f"👉 Params (参数量): {params / 1e6:.2f} M")  # 转换为 M (百万)
    print("=" * 30)


if __name__ == "__main__":
    get_model_complexity()