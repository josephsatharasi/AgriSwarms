"""Model loading and prediction for AgriSwarms.

Keeps the same preprocessing and spray-area rules as demo/app.py, so the
React UI and the Gradio demo give the same numbers.
"""
import base64
import io
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation


def _find_project_root():
    """The project folder is the first parent folder that contains models/."""
    here = Path(__file__).resolve()
    for folder in here.parents:
        if (folder / "models").is_dir():
            return folder
    return here.parents[1]


ROOT = _find_project_root()
CKPT = ROOT / "models" / "rgb_lr3e4_epoch25.pt"
W, H = 480, 360          # tile size the model was trained on
PAD_H = 384              # height padded to a multiple of 32
MARGIN_PX = 5            # safety margin around each detected weed
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# soil, crop, weed (RGB)
COLOURS = np.array([[0, 0, 0], [0, 200, 0], [230, 0, 0]], dtype=np.uint8)
CLASS_NAMES = ["soil", "crop", "weed"]

_model = None


def load_model():
    """Load the checkpoint once. Called at server start-up."""
    global _model
    if _model is None:
        if not CKPT.exists():
            raise FileNotFoundError(f"Model file not found: {CKPT}")
        m = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=3)
        state = torch.load(CKPT, map_location=DEVICE)
        m.load_state_dict(state["model"])
        _model = m.to(DEVICE).eval()
    return _model


def _predict(rgb):
    """rgb: float array (H, W, 3) in 0-1. Returns class map (H, W): 0 soil, 1 crop, 2 weed."""
    model = load_model()
    x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)
    x = F.pad(x, (0, 0, 0, PAD_H - x.shape[-2]))
    with torch.no_grad():
        out = model(x.to(DEVICE))[0, :, : rgb.shape[0], :]
    return out.argmax(0).cpu().numpy()


def _png_base64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analyse_image_bytes(data: bytes) -> dict:
    """Run the model on an uploaded image and return the map and spray estimate."""
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:  # not a readable image
        raise ValueError("The file is not a readable image.") from exc

    rgb = np.asarray(img.resize((W, H))).astype(np.float32) / 255
    pred = _predict(rgb)
    field = np.ones((H, W), dtype=bool)  # whole image is treated as the field

    base = (rgb * 255).astype(np.uint8)
    overlay = base.copy()
    mask = pred > 0
    overlay[mask] = (0.5 * base[mask] + 0.5 * COLOURS[pred][mask]).astype(np.uint8)

    weed = (pred == 2) & field
    spray = binary_dilation(weed, iterations=MARGIN_PX) & field
    uniform = int(field.sum())
    targeted = int(spray.sum())

    shares = {
        name: round(float((pred == i).sum()) / pred.size * 100, 1)
        for i, name in enumerate(CLASS_NAMES)
    }

    return {
        "image_size": {"width": W, "height": H},
        "class_share_percent": shares,
        "spray_share_percent": round(targeted / uniform * 100, 1) if uniform else 0.0,
        "estimated_saving_percent": round((1 - targeted / uniform) * 100, 1) if uniform else 0.0,
        "weed_pixels": int(weed.sum()),
        "margin_px": MARGIN_PX,
        "original_png": _png_base64((rgb * 255).astype(np.uint8)),
        "overlay_png": _png_base64(overlay),
    }