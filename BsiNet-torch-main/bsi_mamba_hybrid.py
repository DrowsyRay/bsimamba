import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS
from models import NetModule, SpatialGroupEnhance


class BsiMambaHybrid(nn.Module):
    def __init__(self, num_classes=2):
        super(BsiMambaHybrid, self).__init__()

        # ==========================================
        # 🟢 第一阶段：CNN 视觉先锋 (Stem)
        # 专门负责在高分辨率下抓取真实的 2D 田埂物理边界
        # ==========================================
        self.cnn_stem1 = NetModule(3, 16)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.cnn_stem2 = NetModule(16, 32)
        self.pool2 = nn.MaxPool2d(2, 2)

        # ==========================================
        # 🔴 第二阶段：Mamba 战略大脑 (Body)
        # 接收 CNN 缩小后的 128x128 特征，极速扫描大局
        # ==========================================
        self.encoder = SAVSS(
            arch='Crack',
            in_channels=32,  # 🚨 极其关键：告诉 Mamba，接收的是 CNN 提炼的 32 通道特征！
            out_indices=(0, 1),  # 🚨 我们只需要 Mamba 吐出最深层的两个特征 (128通道和64通道)
            drop_path_rate=0.2,
            final_norm=True,
            convert_syncbn=True
        )

        # ==========================================
        # 🟡 第三阶段：U-Net 完美缝合颈部 (Neck)
        # 将深层的“大局”与浅层的“高清边界”一层层缝合
        # ==========================================
        # 1. Mamba 内部深层特征缝合 (128c + 64c -> 64c)
        self.conv_d3 = NetModule(128 + 64, 64)

        # 2. 与 CNN 提取的 128x128 边缘特征缝合 (64c + 32c -> 32c)
        self.conv_d2 = NetModule(64 + 32, 32)

        # 3. 与 CNN 提取的 256x256 极致边缘特征缝合 (32c + 16c -> 16c)
        self.conv_d1 = NetModule(32 + 16, 16)

        self.sge = SpatialGroupEnhance(16)

        # ==========================================
        # 🔵 第四阶段：多任务输出头 (Heads)
        # ==========================================
        self.out_mask = nn.Conv2d(16, num_classes, 1)
        self.out_boundary = nn.Conv2d(16, num_classes, 1)
        self.out_distance = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        input_shape = x.shape[2:]  # 记住原始尺寸 512x512

        # ------------------------------------------
        # 1. 先锋出击：CNN 提取浅层特征
        # ------------------------------------------
        cnn_f1_pre = self.cnn_stem1(x)  # (B, 16, 512, 512)
        cnn_f1 = self.pool1(cnn_f1_pre)  # ⭐️ 获得 256x256 的极致边缘 (16通道)

        cnn_f2_pre = self.cnn_stem2(cnn_f1)  # (B, 32, 256, 256)
        cnn_f2 = self.pool2(cnn_f2_pre)  # ⭐️ 获得 128x128 的次级边缘 (32通道)

        # ------------------------------------------
        # 2. 主力进场：Mamba 提取深层全局特征
        # ------------------------------------------
        # 送入 Mamba 的是极其轻量的 (B, 32, 128, 128)
        mamba_features = self.encoder(cnn_f2)

        # Mamba 吐出两个 64x64 尺寸的深层特征
        mamba_f4 = mamba_features[0]  # (B, 128, 64, 64)
        mamba_f3 = mamba_features[1]  # (B, 64, 64, 64)

        # ------------------------------------------
        # 3. 妙手回春：解码器逐级缝合
        # ------------------------------------------
        # (1) Mamba 内部特征直接拼合 (尺寸都是 64x64)
        d3 = self.conv_d3(torch.cat([mamba_f4, mamba_f3], dim=1))  # 输出 64x64

        # (2) 第一次上采样，强行注入 128x128 的 CNN 物理边缘！
        d2_up = F.interpolate(d3, size=cnn_f2.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.conv_d2(torch.cat([d2_up, cnn_f2], dim=1))  # 输出 128x128

        # (3) 第二次上采样，强行注入 256x256 的 CNN 物理边缘！
        d1_up = F.interpolate(d2, size=cnn_f1.shape[2:], mode='bilinear', align_corners=True)
        d1 = self.conv_d1(torch.cat([d1_up, cnn_f1], dim=1))  # 输出 256x256

        # ------------------------------------------
        # 4. 注意力聚焦与任务分发
        # ------------------------------------------
        d1 = self.sge(d1)

        # 最后，把富含完美边界的特征图放大回 512x512 原图尺寸
        out_feat = F.interpolate(d1, size=input_shape, mode='bilinear', align_corners=True)

        mask = self.out_mask(out_feat)
        boundary = self.out_boundary(out_feat)
        distance = self.out_distance(out_feat)

        # 规范化输出格式
        mask = F.log_softmax(mask, dim=1)
        boundary = F.log_softmax(boundary, dim=1)
        distance = torch.sigmoid(distance)

        return mask, boundary, distance


# ==========================================
# 本地测试代码 (一键验货)
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BsiMambaHybrid().to(device)
    print(f"✅ 终极混合架构创建成功！正在使用: {device}")

    # 模拟一张 512x512 的输入图
    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    out1, out2, out3 = model(dummy_input)

    print("Mask 分支输出:", out1.shape)
    print("Boundary 分支输出:", out2.shape)
    print("Distance 分支输出:", out3.shape)
    print("🎉 恭喜！你的 CNN-Mamba Hybrid 完美通关测试！")