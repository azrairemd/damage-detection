"""class reduction and binary metrics (same definitions as the KATE-CD paper)"""
import torch

REPORTS = {
    "report_a": [2,3,4], # minor included
    "report_b": [3,4],
}

REPORTS_NO_DAMAGE = {
    "report_a": [1, 2, 3],  # minor included
    "report_b": [2, 3],     # minor excluded
}


def damage_probability(logits, damage_classes):
    probs = torch.softmax(logits.float(), dim=1)
    return probs[:, damage_classes].sum(dim=1)


class BinaryMetric:
    def __init__(self):
        self.reset()

   
    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, pred, target):
        pred = pred.bool()
        target = target.bool()
        self.tp += (pred & target).sum().item()
        self.fp += (pred & ~target).sum().item()
        self.fn += (~pred & target).sum().item()
        self.tn += (~pred & ~target).sum().item()

   
    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0                       
        iou_undamaged = tn / (tn + fp + fn) if tn + fp + fn > 0 else 0.0             
        miou = (iou + iou_undamaged) / 2
        total = tp + fp + fn + tn
        accuracy = (tp + tn) / total if total > 0 else 0.0                           
        return {"precision": precision, "recall": recall, "f1": f1, "iou": iou,
                "iou_undamaged": iou_undamaged, "miou": miou, "accuracy": accuracy,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn}