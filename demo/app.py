"""Gradio demo: soil / crop / weed map from a top-down RGB drone image.

Run from the project folder:  python demo/app.py
Needs: the trained checkpoint copied to models/rgb_lr3e4_epoch25.pt
       the RedEdge test folder (flight 003) under data/raw/Tiles/ for the examples tab
"""
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import list_frames, load_channels, load_label  # noqa: E402

CKPT = ROOT / "models" / "rgb_lr3e4_epoch25.pt"
DATA = ROOT / "data" / "raw" / "Tiles"
TEST_FLIGHT = "003"
MARGIN_PX = 5          # safety margin around each detected weed
W, H = 480, 360        # tile size the model was trained on
PAD_H = 384            # height padded to a multiple of 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLOURS = np.array([[0, 0, 0], [0, 200, 0], [230, 0, 0]], dtype=np.uint8)  # soil, crop, weed

# ---- load the model once at start-up ----
model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=3)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE)["model"])
model.to(DEVICE).eval()

# ---- pick a few test frames for the examples tab ----
frames = list_frames(DATA, [TEST_FLIGHT], "RedEdge") if (DATA / "RedEdge" / TEST_FLIGHT).exists() else []
if frames:
    idx = np.linspace(0, len(frames) - 1, min(5, len(frames))).astype(int)
    EXAMPLES = {f"Test frame {frames[i][1]}": frames[i] for i in idx}
else:
    EXAMPLES = {}


def predict(rgb):
    """rgb: float array (H, W, 3) in 0-1. Returns class map (H, W): 0 soil, 1 crop, 2 weed."""
    x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)
    x = F.pad(x, (0, 0, 0, PAD_H - x.shape[-2]))
    with torch.no_grad():
        out = model(x.to(DEVICE))[0, :, :rgb.shape[0], :]
    return out.argmax(0).cpu().numpy()


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def build_outputs(rgb, pred, field, truth=None):
    base = (rgb * 255).astype(np.uint8)
    blend = base.copy()
    mask = pred > 0
    blend[mask] = (0.5 * base[mask] + 0.5 * COLOURS[pred][mask]).astype(np.uint8)

    weed = (pred == 2) & field
    spray = binary_dilation(weed, iterations=MARGIN_PX) & field
    uniform = int(field.sum())
    targeted = int(spray.sum())
    saving = 1 - targeted / uniform if uniform else 0.0
    spray_share = targeted / uniform if uniform else 0.0

    lines = [
        f"**Field area sprayed (targeted): {spray_share:.1%}** of the field.",
        f"Spraying everything would cover 100%, so the saving is **{saving:.1%}**.",
        f"Weed pixels found: {int(weed.sum()):,}.",
        f"Safety margin around each weed: {MARGIN_PX} pixels.",
    ]
    if truth is not None:
        lines.append(
            f"Compared with the true labels: crop IoU {iou((pred == 1) & field, (truth == 1) & field):.2f}, "
            f"weed IoU {iou((pred == 2) & field, (truth == 2) & field):.2f}."
        )
    return blend, "\n\n".join(lines)


def run_example(name):
    if name not in EXAMPLES:
        return None, "No test frames found. Check the data folder."
    flight, stem = EXAMPLES[name]
    rgb = load_channels(flight, stem, ["RGB"]).transpose(1, 2, 0)
    truth = load_label(flight, stem)
    field = truth != 255
    return build_outputs(rgb, predict(rgb), field, truth=truth)


def run_upload(img):
    if img is None:
        return None, "Upload an image first."
    rgb = np.asarray(Image.fromarray(img).convert("RGB").resize((W, H))).astype(np.float32) / 255
    field = np.ones((H, W), dtype=bool)
    return build_outputs(rgb, predict(rgb), field, truth=None)


with gr.Blocks(title="AgriSwarms demo") as demo:
    gr.Markdown(
        "# AgriSwarms: weed, crop and soil map from a drone image\n"
        "Colour key: **green = crop, red = weed, black = soil.** "
        "The model was trained on top-down RGB images of sugar beet fields."
    )
    with gr.Tab("Test examples"):
        dd = gr.Dropdown(choices=list(EXAMPLES) or ["(no test frames found)"],
                         value=next(iter(EXAMPLES), None), label="Test frame")
        btn = gr.Button("Run")
        out_img = gr.Image(label="Prediction")
        out_txt = gr.Markdown()
        btn.click(run_example, dd, [out_img, out_txt])

    with gr.Tab("Upload a drone image"):
        gr.Markdown(
            "Works best with **top-down RGB images of sugar beet fields** at a similar height. "
            "Other photos will give a map, but it may be wrong."
        )
        inp = gr.Image(type="numpy", label="Drone image")
        btn2 = gr.Button("Run")
        out2 = gr.Image(label="Prediction")
        txt2 = gr.Markdown()
        btn2.click(run_upload, inp, [out2, txt2])

if __name__ == "__main__":
    demo.launch()