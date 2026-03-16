import numpy as np
from sklearn.metrics import f1_score

class DamageEvaluator:
    def __init__(self):
        pass

    def compute_xview2(self, pred, gt):
        # Localization F1: Phát hiện tòa nhà (Binary) [cite: 217, 534]
        loc_gt = (gt > 0).astype(np.uint8)
        loc_pred = (pred > 0).astype(np.uint8)
        f1_loc = f1_score(loc_gt.flatten(), loc_pred.flatten(), average='binary')

        # Classification F1: Phân loại 4 mức độ (chỉ tính trên pixel tòa nhà) [cite: 217, 540]
        mask = gt > 0
        if not np.any(mask):
            f1_cls = 0
        else:
            f1_cls = f1_score(gt[mask], pred[mask], labels=[1, 2, 3], average='macro', zero_division=0)

        # xView2 Weighted Metric 
        total_score = 0.3 * f1_loc + 0.7 * f1_cls
        return total_score, f1_loc, f1_cls