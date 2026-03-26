import os
import cv2
import numpy as np
from tqdm import tqdm
from skimage import measure


def calculate_obia_metrics(pred_dir, gt_dir):
    preds = os.listdir(pred_dir)

    total_goc = 0.0
    total_guc = 0.0
    total_gtc = 0.0
    valid_images = 0

    print(f"🔍 正在进行对象级拓扑分析 (完全按照文献公式重构)...")

    for pred_name in tqdm(preds):
        if not pred_name.endswith(('.tif', '.png', '.jpg')):
            continue

        pred_path = os.path.join(pred_dir, pred_name)
        gt_path = os.path.join(gt_dir, pred_name)

        if not os.path.exists(gt_path):
            continue

        # 1. 读取并二值化
        pred_img = (cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        gt_img = (cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

        # 2. 提取连通域
        pred_labeled = measure.label(pred_img, connectivity=2)
        gt_labeled = measure.label(gt_img, connectivity=2)

        pred_regions = measure.regionprops(pred_labeled)
        gt_regions = measure.regionprops(gt_labeled)

        # 边缘情况处理：如果两者都是全黑
        if len(gt_regions) == 0 and len(pred_regions) == 0:
            continue
        # 如果预测为空但有真实值，或者有预测但真实为空，视作最大误差
        if len(pred_regions) == 0 or len(gt_regions) == 0:
            total_goc += 1.0
            total_guc += 1.0
            total_gtc += 1.0
            valid_images += 1
            continue

        # 提前提取真实地块的面积字典，方便后续按 label 查找
        gt_area_dict = {r.label: r.area for r in gt_regions}
        # 预测地块的总面积 (用于加权)
        pred_total_area = sum([r.area for r in pred_regions])

        img_goc = 0.0
        img_guc = 0.0
        img_gtc = 0.0

        # 3. 按照文献逻辑：统一遍历分类出的对象 Mi (预测地块)
        for pred_reg in pred_regions:
            # 提取当前预测地块的 mask
            pred_mask = (pred_labeled == pred_reg.label)

            # 找到与当前预测地块重叠的所有真实地块的 label
            intersect_gts = gt_labeled[pred_mask]
            intersect_gts = intersect_gts[intersect_gts != 0]

            if len(intersect_gts) == 0:
                # 极端情况：预测出来的地块完全没有命中任何真实地块 (完全误报)
                oc = 1.0
                uc = 1.0
            else:
                # 找到具有"最大重叠面积"的参考对象 Oi
                labels, counts = np.unique(intersect_gts, return_counts=True)
                max_idx = np.argmax(counts)
                best_gt_label = labels[max_idx]  # Oi 的 label
                max_intersect_area = counts[max_idx]  # area(Mi ∩ Oi)

                gt_area = gt_area_dict[best_gt_label]  # area(Oi)

                # 计算 OC 和 UC
                oc = 1.0 - (max_intersect_area / gt_area)
                uc = 1.0 - (max_intersect_area / pred_reg.area)

            # 计算单个对象的总误差 TC (均方根)
            tc = np.sqrt((oc ** 2 + uc ** 2) / 2.0)

            # 根据 Mi 的面积计算权重
            weight = pred_reg.area / pred_total_area

            # 累加到整张图的指标中
            img_goc += oc * weight
            img_guc += uc * weight
            img_gtc += tc * weight

        total_goc += img_goc
        total_guc += img_guc
        total_gtc += img_gtc
        valid_images += 1

    if valid_images > 0:
        final_goc = total_goc / valid_images
        final_guc = total_guc / valid_images
        final_gtc = total_gtc / valid_images

        print("\n" + "=" * 45)
        print(f"🌍 拓扑结构评估报告 (严格基于文献对象级指标):")
        print(f"👉 GOC (过分类误差): {final_goc:.4f}")
        print(f"👉 GUC (欠分类误差): {final_guc:.4f}")
        print(f"👉 GTC (总体误差)  : {final_gtc:.4f}")
        print("=" * 45)


if __name__ == "__main__":
    PREDICT_FOLDER = './save_cnnmamba_w155'
    GROUND_TRUTH_FOLDER = './test/mask'
    calculate_obia_metrics(PREDICT_FOLDER, GROUND_TRUTH_FOLDER)