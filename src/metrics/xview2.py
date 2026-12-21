"""xView2 metric: localization F1, damage F1, the overall score and IoU per class."""
from src.data.labels import IGNORE

def f1_score(tp, fp, fn):
    if tp + fp + fn == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)

def harmonic_mean(scores):
    if min(scores) == 0:
        return 0.0
    return len(scores) / sum(1 / s for s in scores)

# num_classes = 4: background, minor, major, destroyed ( no damage = background)
class XView2Metric:
    def __init__(self, num_classes=5):
        self.num_classes = num_classes
        self.damage_classes = list(range(1, num_classes))
        self.reset()

    def reset(self):
        self.loc = [0, 0, 0]                                     
        self.dmg = {c: [0, 0, 0] for c in self.damage_classes}   
        self.iou = {c: [0, 0, 0] for c in range(self.num_classes)}  

    def update(self, pred, target):
        valid = target != IGNORE
        pred = pred[valid]
        target = target[valid]

        pred_building = pred > 0
        true_building = target > 0
        self.loc[0] += (pred_building & true_building).sum().item()
        self.loc[1] += (pred_building & ~true_building).sum().item()
        self.loc[2] += (~pred_building & true_building).sum().item()

        pred_dmg = pred[true_building]
        true_dmg = target[true_building]
        for c in self.damage_classes:
            self.dmg[c][0] += ((pred_dmg == c) & (true_dmg == c)).sum().item()
            self.dmg[c][1] += ((pred_dmg == c) & (true_dmg != c)).sum().item()
            self.dmg[c][2] += ((pred_dmg != c) & (true_dmg == c)).sum().item()

        for c in range(self.num_classes):
            self.iou[c][0] += ((pred == c) & (target == c)).sum().item()
            self.iou[c][1] += ((pred == c) & (target != c)).sum().item()
            self.iou[c][2] += ((pred != c) & (target == c)).sum().item()

    def compute_f1(self):
        f1_loc = f1_score(self.loc[0], self.loc[1], self.loc[2])

        f1_per_class = {}
        for c in self.damage_classes:
            tp, fp, fn = self.dmg[c]
            f1_per_class[c] = f1_score(tp, fp, fn)

        f1_dmg = harmonic_mean(list(f1_per_class.values()))
        score = 0.3 * f1_loc + 0.7 * f1_dmg

        iou_per_class = {}
        for c in range(self.num_classes):
            tp, fp, fn = self.iou[c]
            iou_per_class[c] = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
        miou = sum(iou_per_class.values()) / self.num_classes
        miou_damage = sum(iou_per_class[c] for c in self.damage_classes) / len(self.damage_classes)

        return {"score": score, "f1_loc": f1_loc, "f1_dmg": f1_dmg, "f1_per_class": f1_per_class,
                "iou_per_class": iou_per_class, "miou": miou, "miou_damage": miou_damage}