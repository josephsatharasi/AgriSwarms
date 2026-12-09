import csv, random, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import CFG
from dataset import WeedMapDataset, list_frames

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Tiles"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
N_CLASSES = 3
PAD_H = 384  # 360 -> 384 so the height is divisible by 32 (U-Net requirement)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pad(x, y):
    extra = PAD_H - x.shape[-2]
    x = F.pad(x, (0, 0, 0, extra), value=0.0)
    y = F.pad(y, (0, 0, 0, extra), value=255)
    return x, y


def collate_padded(batch):
    xs, ys = zip(*[pad(x, y) for x, y in batch])
    return torch.stack(xs), torch.stack(ys)


def confusion(pred, y):
    m = y != 255
    p, t = pred[m].cpu().numpy(), y[m].cpu().numpy()
    return np.bincount(t * N_CLASSES + p, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def metrics(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
    return {
        "mIoU": float(np.nanmean(iou)),
        "IoU_bg": iou[0],
        "IoU_crop": iou[1],
        "IoU_weed": iou[2],
        "prec_weed": prec[2],
        "rec_weed": rec[2],
    }


def subset(items, frac, seed):
    if frac >= 1.0:
        return items
    rng = random.Random(seed)
    k = max(1, int(len(items) * frac))
    return rng.sample(items, k)


def main():
    set_seed(CFG["seed"])
    C = CFG
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    train_items = list_frames(DATA, C["train_flights"], C["sensor"])
    val_items = list_frames(DATA, C["val_flights"], C["sensor"])
    train_items = subset(train_items, C["subset_frac"], C["seed"])
    val_items = subset(val_items, C["subset_frac"], C["seed"])
    print(f"train frames: {len(train_items)}, val frames: {len(val_items)}")

    train_ds = WeedMapDataset(train_items, C["channels"])
    val_ds = WeedMapDataset(val_items, C["channels"])
    train_dl = DataLoader(train_ds, batch_size=C["batch_size"], shuffle=True,
                          num_workers=0, collate_fn=collate_padded)
    val_dl = DataLoader(val_ds, batch_size=C["batch_size"], shuffle=False,
                        num_workers=0, collate_fn=collate_padded)

    in_ch = train_ds[0][0].shape[0]
    model = smp.Unet(encoder_name=C["encoder"], encoder_weights=C["weights"],
                     in_channels=in_ch, classes=N_CLASSES).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C["epochs"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    csv_path = RESULTS / f"{C['name']}_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "mIoU", "IoU_bg", "IoU_crop",
                                "IoU_weed", "prec_weed", "rec_weed"])

    for epoch in range(1, C["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
            n += x.size(0)

        model.eval()
        cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                cm += confusion(pred, y)
        m = metrics(cm)
        train_loss = total / n
        print(f"epoch {epoch}: loss {train_loss:.4f}  mIoU {m['mIoU']:.4f}  "
              f"crop IoU {m['IoU_crop']:.4f}  weed IoU {m['IoU_weed']:.4f}")

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(train_loss, 5), round(m["mIoU"], 5),
                                    round(m["IoU_bg"], 5), round(m["IoU_crop"], 5),
                                    round(m["IoU_weed"], 5), round(m["prec_weed"], 5),
                                    round(m["rec_weed"], 5)])
        torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": C},
                   MODELS / f"{C['name']}_epoch{epoch}.pt")
        scheduler.step()


if __name__ == "__main__":
    main()