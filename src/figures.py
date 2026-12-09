"""Figures and per-frame error analysis for the RGB model on the test flight (003)."""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import CFG
from dataset import list_frames, load_channels, load_label
from train import N_CLASSES, DATA, RESULTS, PAD_H

CKPT = Path("/content/drive/MyDrive/AgriSwarms/outputs/models/rgb_lr3e4_epoch25.pt")
TEST_FLIGHTS = ["003"]
CHANNELS = ["RGB"]
FIG = RESULTS / "figures"

# Run name -> results file prefix (final epoch is used for the bar chart)
RUNS = {
    "RGB\nseed 42": "rgb_lr3e4",
    "RGB\nseed 7": "rgb_seed7",
    "RGB+NIR\nseed 42": "rgbnir_lr3e4",
    "RGB+NIR\nseed 7": "rgbnir_seed7",
    "RGB+NIR+NDVI\nseed 42": "rgbnirndvi_lr3e4",
}


def final_row(name):
    with open(RESULTS / f"{name}_metrics.csv") as f:
        return list(csv.DictReader(f))[-1]


def bar_chart():
    labels, crop, weed = [], [], []
    for label, name in RUNS.items():
        r = final_row(name)
        labels.append(label)
        crop.append(float(r["IoU_crop"]))
        weed.append(float(r["IoU_weed"]))
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w / 2, crop, w, label="Crop IoU")
    ax.bar(x + w / 2, weed, w, label="Weed IoU")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU at final epoch (validation flight 004)")
    ax.set_title("Validation: input channels and random seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "validation_comparison.png", dpi=150)
    plt.close(fig)
    print("saved: validation_comparison.png")


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def per_frame(model, device, items):
    rows, store = [], {}
    for flight, stem in items:
        x = torch.from_numpy(load_channels(flight, stem, CHANNELS))
        lab = load_label(flight, stem)
        xp = F.pad(x, (0, 0, 0, PAD_H - x.shape[-2]))
        with torch.no_grad():
            out = model(xp.unsqueeze(0).to(device))[0, :, :x.shape[-2], :]
        p = out.argmax(0).cpu().numpy()

        valid = lab != 255
        weed_pred = (p == 2) & valid
        weed_gt = lab == 2
        crop_pred = (p == 1) & valid
        crop_gt = lab == 1
        rec = {
            "frame": f"{flight.name}_{stem}",
            "weed_px": int(weed_gt.sum()),
            "weed_IoU": iou(weed_pred, weed_gt),
            "crop_IoU": iou(crop_pred, crop_gt),
            "missed_weed_px": int((weed_gt & ~weed_pred).sum()),
            "false_weed_px": int((weed_pred & ~weed_gt).sum()),
        }
        rows.append(rec)
        store[rec["frame"]] = (x.permute(1, 2, 0).numpy(), lab, p)
    return rows, store


def show_examples(rows, store, picks, title, fname):
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.4 * len(picks)))
    cmap = ListedColormap(["black", "green", "red", "white"])
    for i, rec in enumerate(picks):
        img, lab, p = store[rec["frame"]]
        disp_lab = lab.copy().astype(np.int16)
        disp_lab[lab == 255] = 3
        disp_pred = p.copy().astype(np.int16)
        disp_pred[lab == 255] = 3
        axes[i, 0].imshow(np.clip(img, 0, 1))
        axes[i, 0].set_title(f"{rec['frame']} RGB", fontsize=9)
        axes[i, 1].imshow(disp_lab, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
        axes[i, 1].set_title("Truth (green crop, red weed, white invalid)", fontsize=8)
        axes[i, 2].imshow(disp_pred, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
        axes[i, 2].set_title(f"Prediction, weed IoU {rec['weed_IoU']:.2f}", fontsize=8)
        for a in axes[i]:
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=130)
    plt.close(fig)
    print(f"saved: {fname}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bar_chart()

    items = list_frames(DATA, TEST_FLIGHTS, CFG["sensor"])
    model = smp.Unet(encoder_name=CFG["encoder"], encoder_weights=None,
                     in_channels=3, classes=N_CLASSES)  # RGB = 3 input channels
    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    rows, store = per_frame(model, device, items)

    out = FIG / "test_per_frame.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved: {out.name}")

    weedy = [r for r in rows if r["weed_px"] > 0 and not np.isnan(r["weed_IoU"])]
    ious = np.array([r["weed_IoU"] for r in weedy])
    print(f"frames: {len(rows)}, frames with weed: {len(weedy)}")
    print(f"median weed IoU per frame: {np.median(ious):.3f}")
    print(f"frames with weed IoU below 0.2: {(ious < 0.2).sum()}")

    best = sorted(weedy, key=lambda r: r["weed_IoU"], reverse=True)[:2]
    worst = sorted(weedy, key=lambda r: r["weed_IoU"])[:2]
    show_examples(rows, store, best, "Best test frames (weed IoU)", "examples_best.png")
    show_examples(rows, store, worst, "Worst test frames (weed IoU)", "examples_worst.png")
    print("worst frames:")
    for r in worst:
        print(f"  {r['frame']}: weed IoU {r['weed_IoU']:.3f}, "
              f"missed weed {r['missed_weed_px']}, false weed {r['false_weed_px']}")


if __name__ == "__main__":
    main()