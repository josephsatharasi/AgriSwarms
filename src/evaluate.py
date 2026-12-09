"""Final test: score a trained model on the held-out test flight (003). Run once."""
import csv, sys
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import CFG
from dataset import WeedMapDataset, list_frames
from train import collate_padded, confusion, metrics, N_CLASSES, DATA, RESULTS

# Saved checkpoint from the RGB run (trained on 000, 001, 002; epoch 25)
CKPT = Path("/content/drive/MyDrive/AgriSwarms/outputs/models/rgb_lr3e4_epoch25.pt")
TEST_FLIGHTS = ["003"]
CHANNELS = ["RGB"]  # must match the saved model, which was trained on RGB only


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    items = list_frames(DATA, TEST_FLIGHTS, CFG["sensor"])
    ds = WeedMapDataset(items, CHANNELS)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0,
                    collate_fn=collate_padded)
    print(f"test frames: {len(ds)}")

    in_ch = ds[0][0].shape[0]
    model = smp.Unet(encoder_name=CFG["encoder"], encoder_weights=None,
                     in_channels=in_ch, classes=N_CLASSES)
    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu()
            cm += confusion(pred, y)

    m = metrics(cm)
    print("TEST flight 003:")
    for k, v in m.items():
        print(f"  {k}: {float(v):.4f}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "test_flight003_rgb.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(m.keys()))
        w.writerow([round(float(v), 5) for v in m.values()])
    print(f"saved: {out}")


if __name__ == "__main__":
    main()