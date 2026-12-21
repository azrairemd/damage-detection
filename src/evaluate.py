"""Evaluation of trained models on the test set."""
import torch
from torch.utils.data import DataLoader
from src.metrics.xview2 import XView2Metric
from src.metrics.binary import BinaryMetric, damage_probability

NUM_CLASSES = 5
IGNORE_INDEX = 255

def load_model(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def update_confusion_matrix(confusion, pred, target, num_classes=NUM_CLASSES):
    valid = target != IGNORE_INDEX
    true = target[valid]
    pred = pred[valid]

    index = true * num_classes + pred
    counts = torch.bincount(index, minlength=num_classes ** 2)
    confusion += counts.reshape(num_classes, num_classes).cpu()

def evaluate(model, dataset, device, num_workers=4, num_classes=NUM_CLASSES):
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    model.eval()

    overall = XView2Metric(num_classes)
    per_type = {}
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    with torch.no_grad():
        for i, (pre, post, mask) in enumerate(data_loader):
            pre = pre.to(device)
            post = post.to(device)
            mask = mask.to(device)
            
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(pre, post)
            pred = logits.argmax(dim=1)

            overall.update(pred, mask)

            disaster_type = dataset.pairs["disaster_type"].iloc[i]
            if disaster_type not in per_type:
                per_type[disaster_type] = XView2Metric(num_classes)
            per_type[disaster_type].update(pred, mask)

            update_confusion_matrix(confusion, pred, mask, num_classes)

    scores_per_type = {t: m.compute_f1() for t, m in per_type.items()}
    return overall.compute_f1(), scores_per_type, confusion
        
def evaluate_binary(model, dataset, device, reports, threshold=0.5, num_workers=4):
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    model.eval()

    metrics = {name: BinaryMetric() for name in reports}

    with torch.no_grad():
        for pre, post, mask in data_loader:
            pre = pre.to(device)
            post = post.to(device)
            mask = mask.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(pre, post)

            # one prediction per report: damaged if p(damaged) > threshold
            for name, damage_classes in reports.items():
                pred = damage_probability(logits, damage_classes) > threshold
                metrics[name].update(pred, mask)

    return {name: m.compute() for name, m in metrics.items()}