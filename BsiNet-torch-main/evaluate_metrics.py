import os
import cv2
import numpy as np
from tqdm import tqdm


def calculate_metrics(pred_dir, gt_dir):
    preds = os.listdir(pred_dir)

    TP, TN, FP, FN = 0, 0, 0, 0

    print(f"🔍 正在对比 {len(preds)} 张预测图和标签图...")
    for pred_name in tqdm(preds):
        if not pred_name.endswith('.tif') and not pred_name.endswith('.png'):
            continue

        # 读取预测图和标签图 (以灰度图模式读取)
        pred_path = os.path.join(pred_dir, pred_name)
        gt_path = os.path.join(gt_dir, pred_name)  # 假设预测图和标签图名字完全一样

        if not os.path.exists(gt_path):
            print(f"⚠️ 找不到对应的标签图: {gt_path}")
            continue

        pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

        # 二值化确保只有 0 和 1 (假设 255 是目标/农田)
        pred_bin = (pred_img > 127).astype(np.uint8)
        gt_bin = (gt_img > 127).astype(np.uint8)

        # 计算混淆矩阵的四个元素
        TP += np.sum((pred_bin == 1) & (gt_bin == 1))  # 预测为真，实际为真 (真正例)
        TN += np.sum((pred_bin == 0) & (gt_bin == 0))  # 预测为假，实际为假 (真负例)
        FP += np.sum((pred_bin == 1) & (gt_bin == 0))  # 预测为真，实际为假 (假正例，误报)
        FN += np.sum((pred_bin == 0) & (gt_bin == 1))  # 预测为假，实际为真 (假负例，漏报)

    # 避免除以 0 的错误
    epsilon = 1e-7

    # 计算指标
    accuracy = (TP + TN) / (TP + TN + FP + FN + epsilon)
    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)
    iou = TP / (TP + FP + FN + epsilon)

    print("\n" + "=" * 40)
    print(f"🏆 模型精度评估报告 (测试集):")
    print(f"👉 Accuracy  (准确率): {accuracy * 100:.2f} %")
    print(f"👉 Precision (精确率): {precision * 100:.2f} %")
    print(f"👉 Recall    (召回率): {recall * 100:.2f} %")
    print(f"👉 F1-Score  (F1分数): {f1_score * 100:.2f} %")
    print(f"👉 IoU       (交并比): {iou * 100:.2f} %")
    print("=" * 40)


if __name__ == "__main__":
    # ⚠️ 请确认以下两个路径是否正确！
    PREDICT_FOLDER = './save_cnnmamba_w155'  # test.py 生成的预测图所在的文件夹
    GROUND_TRUTH_FOLDER = './test/mask'  # 你做测试集时，真实的标签图所在的文件夹

    calculate_metrics(PREDICT_FOLDER, GROUND_TRUTH_FOLDER)