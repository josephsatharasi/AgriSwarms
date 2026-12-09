"""Herbicide savings on the test flight (003): targeted vs uniform spraying. Run once."""
import csv, sys
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import CFG
from dataset import WeedMapDataset, list_frames
from train import collate_padded, N_CLASSES, DATA, RESULTS

CKPT = Path("/content/drive/MyDrive/AgriSwarms/outputs/models/rgb_lr3e4_epoch25.pt")
TEST_FLIGHTS = ["003"]
CHANNELS = ["RGB"]  # must match the saved model
MARGIN_PX = 5       # safety margin around each detected weed, in pixels


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = list_frames(DATA, TEST_FLIGHTS, CFG["sensor"])
    ds = WeedMapDataset(items, CHANNELS)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0,
                    collate_fn=collate_padded)

    in_ch = ds[0][0].shape[0]
    model = smp.Unet(encoder_name=CFG["encoder"], encoder_weights=None,
                     in_channels=in_ch, classes=N_CLASSES)
    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    t = dict(uniform=0, targeted=0, oracle=0,
             weed_total=0, weed_covered=0,
             crop_total=0, crop_sprayed=0)

    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            labels = y.numpy()
            for p, lab in zip(pred, labels):
                valid = lab != 255                  # inside the field
                pred_weed = (p == 2) & valid
                gt_weed = lab == 2
                crop = lab == 1

                spray = binary_dilation(pred_weed, iterations=MARGIN_PX) & valid
                oracle = binary_dilation(gt_weed, iterations=MARGIN_PX) & valid

                t["uniform"] += int(valid.sum())
                t["targeted"] += int(spray.sum())
                t["oracle"] += int(oracle.sum())
                t["weed_total"] += int(gt_weed.sum())
                t["weed_covered"] += int((spray & gt_weed).sum())
                t["crop_total"] += int(crop.sum())
                t["crop_sprayed"] += int((spray & crop).sum())

    savings = 1 - t["targeted"] / t["uniform"]
    oracle_savings = 1 - t["oracle"] / t["uniform"]
    weed_control = t["weed_covered"] / t["weed_total"]
    crop_exposure = t["crop_sprayed"] / t["crop_total"]

    print(f"frames: {len(ds)}, margin: {MARGIN_PX} px")
    print(f"uniform spray area (px):   {t['uniform']}")
    print(f"targeted spray area (px):  {t['targeted']}")
    print(f"herbicide saving (model):  {savings:.2%}")
    print(f"herbicide saving (oracle): {oracle_savings:.2%}")
    print(f"weed pixels covered by spray: {weed_control:.2%}")
    print(f"crop pixels sprayed:          {crop_exposure:.2%}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "savings_flight003_rgb.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["margin_px", "herbicide_saving", "oracle_saving",
                    "weed_covered", "crop_sprayed"])
        w.writerow([MARGIN_PX, round(savings, 5), round(oracle_savings, 5),
                    round(weed_control, 5), round(crop_exposure, 5)])
    print(f"saved: {out}")


if __name__ == "__main__":
    main()