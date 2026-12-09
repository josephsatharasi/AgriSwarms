# AgriSwarms: Progress and Findings (up to 9 December 2026)

## 1. Project setup completed

| Step | Status | Notes |
|---|---|---|
| Project folder created (`AgriSwarms/`) with `data`, `notebooks`, `src`, `results`, `models`, `docs` | Done | Empty folders tracked with `.gitkeep` files |
| Git repository initialized | Done | Branch `main` |
| `.gitignore` created | Done | Excludes `data/`, `models/`, `results/`, `.venv/`, cache files |
| GitHub repository created and pushed | Done | `josephsatharasi/AgriSwarms` |
| Python 3.12 virtual environment (`.venv`) created | Done | Activated in PowerShell |
| Core packages installed | Done | numpy, pandas, matplotlib, scikit-learn, opencv-python, tifffile, rasterio, albumentations, jupyter |
| Deep learning packages installed | Done | torch 2.15.0 (CPU), torchvision, segmentation-models-pytorch 0.6.0 |
| Import check | Passed | `All imports OK 2.15.0+cpu` |

**Note:** A forced push was used once to update `main` on GitHub. Plain `git push` is used from now on.

## 2. Dataset obtained

- **Dataset:** WeedMap, Remote Sensing 2018 release (ETH Zurich)
- **Source:** https://doi.org/10.3929/ethz-c-000788571
- **Package downloaded:** `Tiles.zip` (RedEdge and Sequoia tiles)
- **License (as listed on the ETH page):** In Copyright, Non-Commercial Use Permitted (InC-NC 1.0). Read README.pdf for full terms.
- **Citation:** I. Sa et al., "WeedMap: A Large-Scale Semantic Weed Mapping Framework Using Aerial Multispectral Imaging and Deep Neural Network for Precision Farming," *Remote Sensing* 10(9), 2018, DOI 10.3390/rs10091423

### Folder layout after extraction

```
data/raw/Tiles/
├── RedEdge/   000 to 004   (RGB, B, G, R, RE, NIR, CIR, NDVI channels)
└── Sequoia/   005 to 007   (G, R, RE, NIR, CIR, NDVI channels)

Each flight folder contains:
  tile/<CHANNEL>/frameYYYY.png    input channel images
  mask/frameYYYY.png              valid-area mask
  groundtruth/XXX_frameYYYY_GroundTruth_color.png   colored label (for viewing)
  groundtruth/XXX_frameYYYY_GroundTruth_iMap.png    index label map (for training)
```

### Verified frame counts

| Flight | Sensor | Frames | Channels |
|---|---|---|---|
| 000 | RedEdge | 221 | 8 folders (B, CIR, G, NDVI, NIR, R, RE, RGB) |
| 001 | RedEdge | 176 | same |
| 002 | RedEdge | 252 | same |
| 003 | RedEdge | 204 | same |
| 004 | RedEdge | 117 | same |
| 005 | Sequoia | 272 | 6 folders (CIR, G, NDVI, NIR, R, RE) |
| 006 | Sequoia | 168 | same |
| 007 | Sequoia | 260 | same |

Total: 1,670 frames.

## 3. Label encoding: what the README says vs what the files contain

The README describes the encoding as follows:
- Index map: background = 0, crop = 1, weed = 2, non-class = 10000
- Mask: white = valid, black = invalid

Checking the actual files showed differences:

| Item | README says | Files actually contain (verified on flight 000) |
|---|---|---|
| Crop label | 1 | **10000** (every crop pixel, no pixel with value 1) |
| Non-class | 10000 | Not used for crop; treated as unlabeled |
| Mask valid pixels | white (255) | **0** (valid field); non-zero (255) = outside the field |
| Weed label | 2 | 2 (confirmed) |
| Background label | 0 | 0 (confirmed) |

### How we verified

1. **Colored image vs index map (frame 0100):** Green pixels (crop in the color image) were all 10000 in the index map. Red pixels (weed) were all 2. Black pixels (background) were all 0.
2. **Whole flight 000:** All 884,602 pixels with value 10000 were green in the color image, and every green pixel was 10000. No pixel had value 1.
3. **Mask check (frame 0100):** All weed and crop pixels fell under mask = 0. The mask = 255 area was background only (the black, empty corner of the image).
4. **Mask check (whole flight 000):** 822,543 of 822,697 weed pixels (99.98%) fell under mask = 0. Only 154 fell under mask ≠ 0.

## 4. Corrected label mapping (used for flight 000)

```python
IGNORE = 255

def load_label(flight, stem):
    g = np.array(Image.open(flight / "groundtruth" / f"{flight.name}_{stem}_GroundTruth_iMap.png"))
    m = np.array(Image.open(flight / "mask" / f"{stem}.png"))
    label = np.full(g.shape, IGNORE, dtype=np.uint8)
    label[g == 0] = 0        # background
    label[g == 10000] = 1    # crop (stored as 10000 in these files)
    label[g == 2] = 2        # weed
    label[m != 0] = IGNORE   # mask 255 = outside the field
    return label
```

### Resulting class counts, flight 000 (all 221 frames)

| Label | Meaning | Pixels | Share of all pixels |
|---|---|---|---|
| 0 | Background (valid field) | 13,339,985 | 34.93% |
| 1 | Crop | 884,498 | 2.32% |
| 2 | Weed | 822,543 | 2.15% |
| 255 | Ignored (outside field, or non-class) | 23,141,774 | 60.60% |

Notes:
- Weed count (822,543) matches the valid-area weed count exactly.
- Crop count (884,498) is 104 pixels less than the raw crop count (884,602). Those 104 pixels fall outside the valid mask and are therefore ignored.

## 5. Problems encountered and how they were resolved

| Problem | Cause | Resolution |
|---|---|---|
| `__MACOSX` folder broke the loop over flights | Zip archives created by macOS include metadata folders | Removed the folders; loop now skips non-numeric folders |
| Only RedEdge/000 extracted at first | Flight folders were still zipped (`001.zip` and so on) | Extracted all archives |
| Weed count showed only 154 pixels | Loader treated mask = 255 as valid (the README says white = valid, but the files use 0 for valid) | Inverted the mask rule in `load_label` |
| Crop never appeared (label 1 missing) | Crop is stored as 10000, not 1 | Mapped 10000 to crop |
| First loader run printed old results | Notebook still had the old function defined | Redefined the function and reran the count |

## 6. Open items before training

- [ ] Run the mask and label checks on flights **001 to 004** (RedEdge). Expect weed under mask = 0, crop stored as 10000, and no label value 1.
- [ ] Run the same checks on flights **005 to 007** (Sequoia). The encoding may differ.
- [ ] Email the dataset authors (inkyu.sa@mavt.ethz.ch, raghav.khanna@mavt.ethz.ch, marija.popovic@mavt.ethz.ch) to confirm the actual encoding, and quote the discrepancies.
- [ ] Read README.pdf in full and record its license terms in this file.
- [ ] Decide the train/validation/test split by flight (not by random tile). Example: train on RedEdge 000 to 003, test on 004 (or choose a split that mixes sensors and keeps flights whole).
- [ ] Write the data loader for training (RGB input first, then add NIR and NDVI for the multispectral comparison).
- [ ] Train the RGB baseline on Google Colab or locally, using a small subset first.

## 7. Notes for the paper (methods section)

- Describe the label mapping explicitly: crop = 10000 and mask = 0 for valid, as observed in the released files, and note the discrepancy with the README.
- Report which flights were used for training and testing, and why the split is by flight.
- Report the class counts per flight after the mapping.
- Keep the verification notebook in the repository so the mapping can be reproduced.

## 8. Environment and workflow

- **Local:** Windows, Python 3.12 in `.venv`, Jupyter Notebook for data checks. CPU-only PyTorch.
- **Training (planned):** Google Colab with a free GPU, with checkpoints saved to Google Drive.
- **Version control:** Git and GitHub. Data and model outputs are excluded by `.gitignore`.
- **Writing (optional):** Ollama for local drafting support. It is not used for image analysis.
