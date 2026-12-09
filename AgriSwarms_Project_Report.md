# AgriSwarms: Weed, Crop and Soil Recognition from Drone Images for Targeted Herbicide Spraying

**Project type:** Academic project (AI / Machine Learning, Computer Vision, Precision Agriculture)
**Status:** Model trained, tested, and demonstrated. Written report and figures prepared.

---

## 1. Abstract

Farmers usually spray herbicide across the whole field, but weeds grow in patches. Most of the chemical lands on soil or crop, which wastes money, pollutes soil and water, and speeds up herbicide resistance.

AgriSwarms is a deep-learning system that looks at a top-down drone image and labels every pixel as **soil**, **crop**, or **weed**. A sprayer could then spray only the weed areas.

We trained a U-Net segmentation model with a ResNet-18 encoder on the public WeedMap dataset of sugar beet fields. Using ordinary RGB colour images, the model reached:
- **Crop IoU 0.75** and **weed IoU 0.55** on a flight it never saw during training or model selection.
- **About 90% less area sprayed** than uniform spraying, with a 5-pixel safety margin around detected weeds, while covering **94%** of weed pixels and spraying **4%** of crop pixels.

Adding near-infrared and NDVI channels did not improve results on validation. The work covers sugar beet imagery from one sensor family. Swarm coordination of multiple units is the planned next step and was not built.

**Keywords:** precision agriculture, weed detection, semantic segmentation, U-Net, drone imagery, targeted spraying.

---

## 2. The problem

- Herbicide is usually applied uniformly, even though weeds grow in patches.
- Excess herbicide raises costs, contaminates soil and water, and harms non-target organisms.
- Repeated broad spraying accelerates herbicide resistance, which leads to heavier use over time.

The solution is to find the weeds and spray only them.

![Pipeline](pipeline.png)

*Figure 1. The AgriSwarms pipeline, from image capture to targeted spraying.*

---

## 3. What the system does

Given a drone image of a field, the system returns a map of the same size where:
- **Green** = crop
- **Red** = weed
- **Black** = soil

From that map it estimates the area a targeted sprayer would cover, compared with spraying the whole field.

The result is shown in the demo app (`demo/app.py`). You can pick a test frame, or upload a drone image.

---

## 4. Software packages used

| Package | Version | Purpose in this project | Used in final code? |
|---|---|---|---|
| Python | 3.12 | Main programming language | Yes |
| PyTorch | 2.15 | Builds, trains, and runs the neural network | Yes |
| segmentation-models-pytorch | 0.6.0 | Provides the U-Net architecture and encoders | Yes |
| timm | 1.0.31 | Model library that segmentation-models-pytorch uses for encoders | Indirectly |
| torchvision | 0.29 | Installed with PyTorch; image utilities | Indirectly |
| NumPy | 2.x | Stores images and labels as arrays; computes metrics | Yes |
| Pillow (PIL) | 13.x | Reads PNG images and label maps | Yes |
| SciPy | current | Dilates predicted weed areas to add the safety margin | Yes |
| Matplotlib | 3.11 | Draws the charts and example figures | Yes |
| Gradio | current | Builds the web demo (upload and examples) | Yes |
| tifffile, rasterio | current | Reads GeoTIFF multispectral files (for the full orthomosaics) | Installed; not needed for tiles |
| Albumentations, OpenCV | current | Image augmentation and image processing | Installed; not used in final runs |
| scikit-learn, pandas | current | General data tools | Installed; not used in final runs |
| Jupyter | current | Notebooks for data checks | Yes (data checks) |
| Git and GitHub | current | Version control and sharing | Yes |
| Google Colab (Tesla T4 GPU) | — | Trains the model faster than a laptop CPU | Yes |

Be ready to say which packages were installed but not used. The table shows this.

---

## 5. Models used

### 5.1 U-Net (the main model)

- **What it is:** A convolutional neural network with an encoder that looks at the image at several scales and a decoder that rebuilds a full-size map. Skip connections pass fine detail from the encoder to the decoder.
- **Why it fits:** It labels every pixel, which is exactly what spraying needs. It is widely used for medical and satellite segmentation, and it works with small datasets.
- **Output:** For each pixel, three scores (soil, crop, weed). The highest score is the label.

### 5.2 ResNet-18 encoder

- **What it is:** A 18-layer residual network. It extracts visual features such as edges, leaves, and textures.
- **Why it was chosen:** It is small enough to train on a free Colab GPU, and it is a standard choice.
- **Setting used:** Trained from random starting values (no ImageNet pre-training), so all input channels were learned from this dataset.

### 5.3 Models compared, not chosen

- **Input variants:** RGB, RGB + near-infrared (NIR), and RGB + NIR + NDVI, all with the same U-Net. RGB performed best.
- **Lighter encoders** (MobileNet, EfficientNet) were planned but not tested. They are listed as future work.

---

## 6. Data

**WeedMap (Sa et al., 2018, ETH Zurich).** Drone images of sugar beet fields with pixel-level labels.

| Role | Flights | Notes |
|---|---|---|
| Training | 000, 001, 002 | RedEdge camera |
| Validation | 004 | Used to choose settings |
| Test | 003 | Used once, for the final result |

**Important finding.** The dataset documentation says crop is labelled 1 and that white marks valid pixels in the mask. We checked the files: crop is stored as **10000**, and **0** marks the valid field. Using the documented value would have removed all crop from training. We verified the correct mapping on all eight flights.

---

## 7. Camera and image quality guidance

These are good practices for any drone survey that will be used with this model. Some points are general practice rather than measured for this dataset. Check the WeedMap README for the exact flight settings of the training data.

**Camera type**
- **Minimum:** a standard RGB drone camera. The chosen model uses only RGB, so no special sensor is needed.
- **Optional:** a multispectral camera (for example, a MicaSense RedEdge or Parrot Sequoia). Our tests showed no gain from NIR or NDVI on this data, so it is not needed for this model.

**Flight settings**
- **Height:** keep the ground resolution close to the training data. Check the README for the altitude used. Much higher or lower flights will change how big the weeds look, and the model may fail.
- **Viewing angle:** straight down (nadir). Side-on or angled photos are not supported.
- **Overlap:** flights should overlap enough to stitch a full map (typically 70 to 80% forward and side overlap, which is standard practice).
- **Timing:** midday or consistent daylight. Avoid long shadows (early morning or evening) and wet or dusty conditions.
- **Weather:** clear or evenly overcast sky. Avoid strong sun glare on bare soil.

**Image quality**
- Sharp focus. Blurry images give poor boundaries between weed and crop.
- Consistent exposure across the flight. Auto-exposure changes can make the same plant look different.
- Avoid lens dirt, motion blur, and heavy compression.
- Keep the image size close to the training tiles (480 × 360 pixels). The app resizes uploads to this size automatically.

**Calibration (for multispectral only).** A reference panel photographed before and after each flight helps correct colour and brightness.

**Field conditions the model handles poorly**
- Very young weeds, or weeds much smaller than the crop.
- Shadows and tramlines (dark strips between rows).
- Weeds very close to crop plants.
- Crops or weeds not seen in training.

---

## 8. Results

### 8.1 Validation (flight 004, final epoch)

| Input | Crop IoU | Weed IoU | Average |
|---|---|---|---|
| RGB (seed 42) | 0.724 | 0.563 | 0.644 |
| RGB (seed 7) | 0.713 | 0.544 | 0.628 |
| RGB + NIR (seed 42) | 0.698 | 0.476 | 0.587 |
| RGB + NIR (seed 7) | 0.666 | 0.487 | 0.577 |
| RGB + NIR + NDVI (seed 42) | 0.576 | 0.413 | 0.494 |

### 8.2 Final test (flight 003, 102 frames, used once)

| Metric | Value |
|---|---|
| Crop IoU | 0.746 |
| Weed IoU | 0.548 |
| Soil IoU | 0.968 |
| Weed precision | 0.660 |
| Weed recall | 0.763 |

### 8.3 Herbicide saving (flight 003, 5-pixel margin)

| Measure | Value |
|---|---|
| Saving, model | 89.7% |
| Saving, perfect labels (best case) | 91.3% |
| Weed pixels covered by spray | 94.0% |
| Crop pixels sprayed | 4.0% |

**Reading the numbers.** About two-thirds of predicted weed is truly weed, and about three-quarters of real weed is found. The margin is what lifts weed coverage to 94%, and it also means a small share of crop gets sprayed.

### 8.4 Example results

Insert these figures from the project's `results/figures` folder:
- `validation_comparison.png`: bar chart of the validation runs.
- `examples_best.png`: best test frames (image, truth, prediction).
- `examples_worst.png`: worst test frames, showing the error patterns.

---

## 9. Existing systems: how they compare

Information about commercial systems comes from public sources and from a university talk on one trial. Vendor claims have not been independently verified for every field.

| System | How it works | Advantages | Disadvantages |
|---|---|---|---|
| **John Deere See & Spray** | Cameras on the boom detect weeds and spray each target. Sold as part of Deere sprayers. | Real commercial product, tested on many farms. Deere reports herbicide reduction (see Deere's own publications). | Expensive and tied to Deere machines. Results are vendor-reported. Not open for researchers to inspect. |
| **Carbon Robotics LaserWeeder** | Robot uses lasers to kill weeds without chemicals. | No chemical needed. Works well in vegetable trials. | Very high upfront cost; the first-generation 20-foot unit was about $1.4 million, according to one university talk. Slow: about four acres per hour in onions. Does not stop later germination, so residual herbicide is still needed. Struggles with deep-rooted weeds such as yellow nutsedge. |
| **Ecorobotix ARA** | Camera-based spot sprayer for row crops. | Vendor reports up to 95% less herbicide in a trial. Covers ground much faster than a laser. | Trial results are preliminary (one large, non-replicated commercial trial). Misses some weeds when used alone. Current algorithms cannot yet run as early in the season as growers would like. |

**Where AgriSwarms stands**

| Point | AgriSwarms |
|---|---|
| Cost to adopt | Low. Uses an ordinary RGB camera; no special sensor needed. |
| Transparency | Open code, documented label mapping, and reproducible results. |
| Test rigour | Held-out flight, test used once, results checked over two seeds. |
| Hardware | None. Offline work only. |
| Crop coverage | One crop (sugar beet), one sensor family. |
| Speed and coverage | Not measured on a machine. |
| Savings estimate | Area-based, from image masks. Not measured in the field. |
| Maturity | Research prototype. Commercial systems are far more mature. |

**Our advantages:** low cost, open and reproducible, transparent about its limits, and useful for teaching and research.
**Our disadvantages:** no hardware, no field trial, one crop, and lower accuracy than what commercial systems are likely to reach with much more data.

---

## 10. Applications

- **Precision agriculture:** targeted spraying on boom sprayers, where each nozzle switches on only over weeds.
- **Robotic weeding:** a ground robot or a drone that treats weeds directly.
- **Drone spot-spraying services:** a service that flies a field and sprays only the weed areas.
- **Herbicide-resistance management:** using less chemical slows the spread of resistant weeds.
- **Agricultural research:** mapping weed patches across trial plots.
- **Extension and farm advice:** showing farmers weed maps and how much area they could save.
- **Environmental protection:** less chemical reaches soil, water, and non-target plants.
- **Teaching:** a clear example of computer vision applied to a real problem.

Other crops and weed species need testing before any of these uses. This is a research result, not a field-ready product.

---

## 11. Limitations

- One crop (sugar beet), one sensor family (RedEdge) for the main experiments, and one season.
- The model was trained from random starting values. Pre-trained weights were not tested.
- Validation uses one flight of 82 frames, with two seeds. Treat small differences between runs as indicative.
- Savings come from image masks, not field measurements. They assume equal herbicide per area.
- Real-time operation, spray hardware, and swarm coordination were not tested.
- The demo accepts any image, but the model is only reliable for images similar to its training data.

---

## 12. Future work

1. Test on other crops, such as maize, using the WeedsGalore dataset.
2. Field trials with a real sprayer or drone.
3. Remove very small predicted weed specks, to reduce false sprays (tested only in theory).
4. Lighter models for real-time use on small robots.
5. Swarm coordination: several units sharing detections so no area is missed or sprayed twice.

---

## 13. How to run the demo

```
python demo\app.py
```

Then open the address shown in the terminal. Use the **Test examples** tab to see the model on known frames, or the **Upload a drone image** tab to try your own.

---

## 14. References

- Sa, I., Popović, M., Khanna, R., Chen, Z., Lottes, P., Liebisch, F., Nieto, J., Stachniss, C., Walter, A., & Siegwart, R. (2018). WeedMap: A large-scale semantic weed mapping framework using aerial multispectral imaging and deep neural network for precision farming. *Remote Sensing*, 10(9), 1423. https://doi.org/10.3390/rs10091423
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
- Celikkan, E., et al. (2025). WeedsGalore. [Check the full citation before submission.]
- John Deere. See & Spray technology. https://www.deere.com/en/sprayers/see-spray-select
- Carbon Robotics. LaserWeeder. https://carbonrobotics.com/
- Ecorobotix. ARA. https://ecorobotix.com/
- University of Wisconsin Extension. Practical experiences with laser weeders and intelligent sprayers in vegetable crops. https://cropsandsoils.extension.wisc.edu/articles/practical-experiences-with-laser-weeders-and-intelligent-sprayers-in-vegetable-crops
