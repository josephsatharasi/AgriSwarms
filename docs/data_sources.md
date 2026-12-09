# Data Sources: WeedMap (ETH Zurich, 2018 release)

Last updated: 9 December 2026

## 1. Dataset identity

- **Name:** WeedMap, Remote Sensing 2018 release (tiles)
- **Persistent link:** https://doi.org/10.3929/ethz-c-000788571
- **Publisher:** ETH Zurich Research Collection
- **Citation:** I. Sa, M. Popović, R. Khanna, Z. Chen, P. Lottes, F. Liebisch, J. Nieto, C. Stachniss, A. Walter, R. Siegwart, "WeedMap: A Large-Scale Semantic Weed Mapping Framework Using Aerial Multispectral Imaging and Deep Neural Network for Precision Farming," *Remote Sensing* 10(9), 2018. DOI: 10.3390/rs10091423
- **Dataset documentation:** README.pdf, downloaded from the ETH record (1.72 MB). This PDF is the ASL dataset documentation page, and it is the official readme.

## 2. Files used

| File | Size | Used? | Notes |
|---|---|---|---|
| Tiles.zip | 2187.92 MB | Not as one file | Full tiles package |
| RedEdge tile data 000 to 004 | 637 MB | Yes | RedEdge flights, 8 channel folders |
| Sequoia tile data 005 to 007 | 444 MB | Yes | Sequoia flights, 6 channel folders |
| README.pdf | 1.72 MB | Yes (documentation) | Official readme |
| folderStructure.txt | 24.58 KB | Yes (reference) | Folder layout |
| scripts.zip | 3.63 KB | No | MATLAB scripts, not needed |
| Zoomify.zip | 38.61 MB | No | Orthomosaic viewer, not needed |

## 3. License and rights

- **Rights statement (ETH record):** In Copyright, Non-Commercial Use Permitted (rightsstatements.org, InC-NC 1.0)
- **Use in this project:** Non-commercial academic research.
- **Attribution:** Cite the paper above and the DOI.
- **Open item:** A BSD 2-Clause license text (copyright Roland Siegwart, 2022) was found in a file that was shared with us. Its source is not confirmed. It is not the dataset license. Confirm which file contains it before relying on it.

## 4. Verified folder layout

```
data/raw/Tiles/
├── RedEdge/  000 to 004   tile/{B, CIR, G, NDVI, NIR, R, RE, RGB}, mask/, groundtruth/
└── Sequoia/  005 to 007   tile/{CIR, G, NDVI, NIR, R, RE},         mask/, groundtruth/
```

Frame counts: RedEdge 000 = 221, 001 = 176, 002 = 252, 003 = 204, 004 = 117. Sequoia 005 = 272, 006 = 168, 007 = 260. Total 1,670.

Channel counts: RedEdge has 12 channels in total (R, RE, G, B, RGB×3, CIR×3, NDVI, NIR). Sequoia has 8 channels (RE, G, CIR×3, NDVI, NIR, R). The folder count is 8 for RedEdge and 6 for Sequoia.

## 5. Label encoding: documentation vs files

| Item | Documentation (README.pdf) | Files (verified) |
|---|---|---|
| Crop in index map (iMap) | 1 | **10000** (no pixel has value 1) |
| Weed in index map | 2 | 2 |
| Background in index map | 0 | 0 |
| Non-class in index map | 10000 | Pixels with value 10000 are crop; no separate non-class value was found |
| Mask valid pixels | white (255) = valid | **0 = valid**, non-zero = invalid |
| Colour ground truth | Crop green, weed red, background black | Confirmed on frame 0100 and across all 8 flights |

**Verification performed**
- Flight 000 and all flights 001 to 007 were checked. In every flight, the count of green crop pixels in the colour image equals the count of 10000 pixels in the iMap, and the overlap is complete.
- Weed pixels (value 2) fall almost entirely under mask = 0 in every flight. Between 46 and 180 weed pixels per RedEdge flight, and 0 to 67 per Sequoia flight, fall outside it.
- Crop is never stored as 1 in any flight.

**Label mapping used for training**

```python
IGNORE = 255

def load_label(flight, stem):
    g = np.array(Image.open(flight / "groundtruth" / f"{flight.name}_{stem}_GroundTruth_iMap.png"))
    m = np.array(Image.open(flight / "mask" / f"{stem}.png"))
    label = np.full(g.shape, IGNORE, dtype=np.uint8)
    label[g == 0] = 0        # background
    label[g == 10000] = 1    # crop (stored as 10000 in these files)
    label[g == 2] = 2        # weed
    label[m != 0] = IGNORE   # mask 255 = invalid (mask 0 = valid field)
    return label
```

## 6. Training and testing split

- **Documented counts (README.pdf):** RedEdge training 403 images, testing 94. Sequoia training 227, testing 210.
- **Flight-level assignment:** Not stated in the documentation we have. Do not assume a split until it is confirmed.
- **Next check:** Read Table 1 and Table 4 in Sa et al. (2018). The documentation refers to these for the training and testing datasets.
- **Rule for our experiments:** Split by flight, not by frame, to avoid leakage.

## 7. Open items

- [ ] Confirm the official flight-level training and testing split (Sa et al. 2018, Tables 1 and 4, or the authors).
- [ ] Count frames with at least one valid pixel per flight (mask contains a 0). Record the result here.
- [ ] Confirm the crop and mask encodings with the authors (email below).
- [ ] Identify the source of the BSD 2-Clause text.

## 8. Email to the authors

**To:** inkyu.sa@mavt.ethz.ch
**Cc:** raghav.khanna@mavt.ethz.ch, marija.popovic@mavt.ethz.ch
**Subject:** WeedMap tiles: label encoding and training/testing split

> Dear Dr. Sa,
>
> I am using the WeedMap tiles (2018 release) for an academic research project. Thank you for the dataset and documentation.
>
> While verifying the labels, I found two differences from the README:
>
> 1. The index maps (`_GroundTruth_iMap.png`) store crop pixels as 10000 rather than 1. Every green crop pixel in the colour image corresponds to a 10000 value, and no pixel has the value 1. This holds for all eight flights.
> 2. The masks use 0 for valid field pixels and non-zero for invalid pixels, which is the reverse of "white: valid, black: invalid."
>
> Could you confirm that this is the intended encoding?
>
> I would also like to confirm which flights make up the official training and testing split. The documentation gives image counts (RedEdge 403/94, Sequoia 227/210) but does not list the flights. Could you point me to that information, or to Tables 1 and 4 of the 2018 paper?
>
> Thank you for your help.
>
> Kind regards,
> [Your name]
> [Your affiliation]

## 9. Permissions

- The dataset is used for non-commercial academic research only.
- Derived results (metrics, figures) can be published with citation.
- Do not redistribute the raw tiles. Share only code and derived results.
