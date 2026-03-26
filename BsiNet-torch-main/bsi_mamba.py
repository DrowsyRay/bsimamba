import torch
import torch.nn as nn
import torch.nn.functional as F  # 引入强大的动态插值库

from mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS
from models import NetModule, SpatialGroupEnhance


class BsiMamba(nn.Module):
    def __init__(self, num_classes=2):
        super(BsiMamba, self).__init__()

        # 1. 挂载带完整图纸的 Mamba Encoder
        self.encoder = SAVSS(
            arch='Crack',
            out_indices=(0, 1, 2, 3),
            drop_path_rate=0.2,
            final_norm=True,
            convert_syncbn=True
        )

        # 2. 完美的通道匹配积木
        self.conv_d4 = NetModule(128 + 64, 64)
        self.conv_d3 = NetModule(64 + 32, 32)
        self.conv_d2 = NetModule(32 + 16, 16)
        self.conv_d1 = NetModule(16, 16)

        self.sge = SpatialGroupEnhance(16)

        # 3. 三大任务输出头
        self.out_mask = nn.Conv2d(16, num_classes, 1)
        self.out_boundary = nn.Conv2d(16, num_classes, 1)
        self.out_distance = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        # 获取输入图像的原始尺寸 (例如 512x512)
        input_shape = x.shape[2:]

        # 提取多尺度特征
        features = self.encoder(x)

        # 🚨 核心修正：颠倒接收顺序 (从小尺寸到大尺寸)
        f4 = features[0]  # 最深层，最小尺寸 (128通道)
        f3 = features[1]  # (64通道)
        f2 = features[2]  # (32通道)
        f1 = features[3]  # 最浅层，最大尺寸 (16通道)

        # --- 阶段二：动态尺寸匹配与解码 ---
        # 动态放大 f4，使其尺寸严丝合缝地对齐 f3
        d4 = F.interpolate(f4, size=f3.shape[2:], mode='bilinear', align_corners=True)
        d4 = self.conv_d4(torch.cat([d4, f3], dim=1))

        # 动态放大 d4 对齐 f2
        d3 = F.interpolate(d4, size=f2.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.conv_d3(torch.cat([d3, f2], dim=1))

        # 动态放大 d3 对齐 f1
        d2 = F.interpolate(d3, size=f1.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.conv_d2(torch.cat([d2, f1], dim=1))

        d1 = self.conv_d1(d2)

        # --- 阶段三：注意力增强 ---
        d1 = self.sge(d1)

        # 🚨 核心修正：最后将特征图动态放大回原始图像尺寸 (512x512)
        d1 = F.interpolate(d1, size=input_shape, mode='bilinear', align_corners=True)

        # --- 阶段四：多任务输出 ---
        mask = self.out_mask(d1)
        boundary = self.out_boundary(d1)
        distance = self.out_distance(d1)

        # 🚨 补上原版 BsiNet 专属的激活函数，规范输出格式！
        mask = F.log_softmax(mask, dim=1)
        boundary = F.log_softmax(boundary, dim=1)
        distance = torch.sigmoid(distance)

        return mask, boundary, distance


# ==========================================
# 本地测试代码
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BsiMamba().to(device)
    print(f"模型创建成功，并已加载到: {device}")

    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    out1, out2, out3 = model(dummy_input)

    print("Mask:", out1.shape)
    print("Boundary:", out2.shape)
    print("Distance:", out3.shape)
    print("🎉 恭喜！完美通关所有前向传播障碍！")