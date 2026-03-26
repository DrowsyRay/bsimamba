import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS
from models import NetModule, SpatialGroupEnhance


class BsiMambaParallel(nn.Module):
    def __init__(self, num_classes=2):
        super(BsiMambaParallel, self).__init__()

        # ==========================================
        # 🔴 流派 A：Mamba 主干 (大局观专线)
        # 接收 512x512 原图，吐出 4 个带有全局视野的模糊特征
        # ==========================================
        self.encoder = SAVSS(
            arch='Crack',
            out_indices=(0, 1, 2, 3),
            drop_path_rate=0.2,
            final_norm=True,
            convert_syncbn=True
        )

        # ==========================================
        # 🟢 流派 B：CNN 旁路 (2D 高清田埂专线)
        # 与 Mamba 平行运行！提取绝对清晰的物理边界，绝不进入 Mamba！
        # ==========================================
        self.cnn_stem1 = NetModule(3, 16)  # 提取 512x512 极致边缘 (16通道)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.cnn_stem2 = NetModule(16, 32)  # 提取 256x256 次级边缘 (32通道)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.cnn_stem3 = NetModule(32, 64)  # 提取 128x128 轮廓边缘 (64通道)

        # ==========================================
        # 🟡 终极融合解码器 (Mamba 模糊特征 + CNN 高清边缘 = 完美)
        # ==========================================
        # Stage 4: Mamba_f4插值(128) + Mamba_f3(64) + CNN_f3(64) = 256 通道
        self.conv_d4 = NetModule(128 + 64 + 64, 64)

        # Stage 3: D4插值(64) + Mamba_f2(32) + CNN_f2(32) = 128 通道
        self.conv_d3 = NetModule(64 + 32 + 32, 32)

        # Stage 2: D3插值(32) + Mamba_f1(16) + CNN_f1(16) = 64 通道
        self.conv_d2 = NetModule(32 + 16 + 16, 16)

        self.conv_d1 = NetModule(16, 16)
        self.sge = SpatialGroupEnhance(16)

        # 任务头
        self.out_mask = nn.Conv2d(16, num_classes, 1)
        self.out_boundary = nn.Conv2d(16, num_classes, 1)
        self.out_distance = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        input_shape = x.shape[2:]

        # ------------------------------------------
        # 1. Mamba 流：提取大色块
        # ------------------------------------------
        mamba_features = self.encoder(x)
        m_f4 = mamba_features[0]  # (B, 128, 64, 64)
        m_f3 = mamba_features[1]  # (B, 64, 128, 128)
        m_f2 = mamba_features[2]  # (B, 32, 256, 256)
        m_f1 = mamba_features[3]  # (B, 16, 512, 512)

        # ------------------------------------------
        # 2. CNN 流：提取物理边缘 (平行处理，互不干扰)
        # ------------------------------------------
        c_f1 = self.cnn_stem1(x)  # (B, 16, 512, 512)
        c_f2 = self.cnn_stem2(self.pool1(c_f1))  # (B, 32, 256, 256)
        c_f3 = self.cnn_stem3(self.pool2(c_f2))  # (B, 64, 128, 128)

        # ------------------------------------------
        # 3. 三方会谈：解码器硬核拼接
        # ------------------------------------------
        # 128x128 级别融合
        d4_in = F.interpolate(m_f4, size=m_f3.shape[2:], mode='bilinear', align_corners=True)
        d4 = self.conv_d4(torch.cat([d4_in, m_f3, c_f3], dim=1))

        # 256x256 级别融合 (注入 CNN 高清边缘)
        d3_in = F.interpolate(d4, size=m_f2.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.conv_d3(torch.cat([d3_in, m_f2, c_f2], dim=1))

        # 512x512 级别融合 (注入 CNN 极致边缘)
        d2_in = F.interpolate(d3, size=m_f1.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.conv_d2(torch.cat([d2_in, m_f1, c_f1], dim=1))

        d1 = self.conv_d1(d2)

        # ------------------------------------------
        # 4. 输出
        # ------------------------------------------
        d1 = self.sge(d1)
        d1 = F.interpolate(d1, size=input_shape, mode='bilinear', align_corners=True)

        mask = F.log_softmax(self.out_mask(d1), dim=1)
        boundary = F.log_softmax(self.out_boundary(d1), dim=1)
        distance = torch.sigmoid(self.out_distance(d1))

        return mask, boundary, distance


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BsiMambaParallel().to(device)
    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    out1, out2, out3 = model(dummy_input)
    print("Mask:", out1.shape, "🎊 并联架构跑通！")