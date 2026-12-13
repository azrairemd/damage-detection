"""class reduction"""
import torch

REPORTS = {
    "report_a": [2,3,4], # minor included
    "report_b": [3,4],
}

# damage probability
def damage_probability(logits, damage_classes):
    probs = torch.softmax(logits.float(), dim=1)
    return probs[:, damage_classes].sum(dim=1)

# binary metric for the damaged class
class BinaryMetric:
    def __init__(self):
        self.reset()

    # set all counters to zero
    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0

    # add the counts of one batch (pred and target: 1 = damaged, 0 = undamaged)
    def update(self, pred, target):
        pred = pred.bool()
        target = target.bool()
        self.tp += (pred & target).sum().item()
        self.fp += (pred & ~target).sum().item()
        self.fn += (~pred & target).sum().item()

    # precision, recall, F1 and IoU of the damaged class
    def compute(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}