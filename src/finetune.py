"""Fine-tuning on KATE-CD 2-class head"""
import os
import torch
from segmentation_models_pytorch.base import SegmentationHead

from src.models.siamese_transunet import SiameseTransUNet
from src.metrics.binary import BinaryMetric
from src.train import train_one_epoch, unwrap, append_log



def make_finetune_model(checkpoint_path, device, num_classes=2, model=None):
    if model is None:
        model = SiameseTransUNet(pretrained=False)
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    in_channels = model.head[0].in_channels
    model.head = SegmentationHead(in_channels=in_channels, out_channels=num_classes)
    return model.to(device)


def validate_binary(model, loader, device):
    model.eval()
    metric = BinaryMetric()

    with torch.no_grad():
        for pre, post, mask in loader:
            pre = pre.to(device)
            post = post.to(device)
            mask = mask.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(pre, post)

            pred = logits.argmax(dim=1)
            metric.update(pred, mask)

    return metric.compute()


def fit_binary(model, train_loader, val_loader, loss_fn, optimizer, device, max_epochs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.csv")
    if os.path.exists(log_path):
        os.remove(log_path)

    patience = max(1, int(0.2 * max_epochs))
    best_f1 = -1.0
    epochs_without_improvement = 0
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scaler)
        val = validate_binary(model, val_loader, device)
        print(f"epoch {epoch}/{max_epochs}  train loss {train_loss:.4f}  "
              f"val F1 {val['f1']:.4f}  IoU {val['iou']:.4f}  mIoU {val['miou']:.4f}  OA {val['accuracy']:.4f}  "
              f"precision {val['precision']:.4f}  recall {val['recall']:.4f}")

        append_log(log_path, {"epoch": epoch, "train_loss": train_loss, **val})

        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            epochs_without_improvement = 0
            torch.save(unwrap(model).state_dict(), os.path.join(out_dir, "best.pt"))
            print("  -> new best model saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: no improvement for {patience} epochs")
                break

    return best_f1