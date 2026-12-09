# AgriSwarms: Phase-by-Phase Guide

This guide explains what to do in each phase, why it matters, and how to know it is finished. Complete the phases in order. Each phase builds on the one before it.

**Overall timeline:** about 6 to 8 weeks of steady work.

---

## Phase 1: Finish Data Verification

**Goal:** Confirm that every flight in the dataset uses the same label encoding, and document any differences, before you train anything.

**Time:** 1 to 2 days

### What you need to do

**1.1 Check flights 001 to 004 (RedEdge)**

Open your Jupyter notebook and run this cell:

```python
for fl in ["001", "002", "003", "004"]:
    f = root / "RedEdge" / fl
    w_valid = w_invalid = crop_10000 = crop_1 = 0
    for p in sorted((f / "mask").glob("*.png")):
        m = np.array(Image.open(p))
        g = np.array(Image.open(f / "groundtruth" / f"{fl}_{p.stem}_GroundTruth_iMap.png"))
        w_valid += ((g == 2) & (m == 0)).sum()
        w_invalid += ((g == 2) & (m != 0)).sum()
        crop_10000 += (g == 10000).sum()
        crop_1 += (g == 1).sum()
    print(f"RedEdge/{fl}: weed mask0={w_valid} maskNot0={w_invalid} | crop10000={crop_10000} crop1={crop_1}")
```

**1.2 Check flights 005 to 007 (Sequoia)**

Change the loop and folder names:

```python
for fl in ["005", "006", "007"]:
    f = root / "Sequoia" / fl
    # rest of the cell is the same as above
```

**1.3 Record the results**

Write a table in `docs/progress_and_findings.md` with one row per flight:
- Weed under mask = 0
- Weed under mask ≠ 0
- Crop stored as 10000
- Crop stored as 1

**1.4 Contact the dataset authors**

Email inkyu.sa@mavt.ethz.ch, raghav.khanna@mavt.ethz.ch, and marija.popovic@mavt.ethz.ch. Describe the discrepancy: the README says crop = 1 and white = valid, but the files store crop as 10000 and use 0 for valid. Ask them to confirm. Don't wait for a reply before continuing.

**1.5 Read the README in full**

Open `README.pdf` from the ETH page. Copy its license terms and any usage rules into `docs/data_sources.md`.

### Phase 1 is done when

- Every flight has a row in your results table.
- Any flight that breaks the pattern is noted, with a plan for how to handle it.
- The authors have been contacted.
- License terms are recorded.

---

## Phase 2: Build the Training Pipeline

**Goal:** Turn your notebook experiments into reusable code files that run the same way on your laptop and on Google Colab.

**Time:** 2 to 3 days

### What you need to do

**2.1 Write `src/dataset.py`**

This file loads the images and labels for training. It should:
- Take a list of flight folders and a list of channels (for example, `["RGB"]` or `["RGB", "NIR", "NDVI"]`).
- Stack the selected channels into one input array.
- Call `load_label` to build the label map (crop = 1, weed = 2, background = 0, ignore = 255).
- Return PyTorch tensors.

**2.2 Write `src/train.py`**

This file runs the training loop. It should:
- Set a fixed random seed.
- Use a U-Net model from `segmentation-models-pytorch`.
- Use a loss that ignores label 255 (for example, `CrossEntropyLoss(ignore_index=255)`).
- Compute mIoU and per-class precision and recall on the validation set.
- Save a checkpoint after each epoch.
- Write metrics to a CSV file in `results/`.

**2.3 Write `src/config.py` (or a YAML config)**

Store the settings for each experiment in one place: input channels, architecture, learning rate, batch size, epochs, and seed. This makes each experiment reproducible.

**2.4 Test on a small subset**

Run `train.py` on 10% of the training frames for 2 epochs. This checks that the pipeline works before you spend GPU time.

**2.5 Commit the code**

```
git add src
git commit -m "Add dataset loader and training pipeline"
git push
```

### Phase 2 is done when

- One small training run finishes on your laptop without errors.
- The metrics CSV and a checkpoint file are saved.
- The code is committed to GitHub.

---

## Phase 3: Run the Experiments

**Goal:** Produce the results your paper will report.

**Time:** 2 to 3 weeks (mostly GPU time on Google Colab)

### What you need to do

**3.1 Set your train/test split**

Split by flight, not by random frame. A reasonable starting split:
- Train: RedEdge 000 to 003
- Test: RedEdge 004

Also plan a cross-sensor test later (Phase 3.5). Write the split in `docs/data_sources.md`.

**3.2 Run the RGB baseline**

Train a U-Net using only the RGB channel. Save the config, metrics, and model. This is the reference point for every other experiment.

**3.3 Run the multispectral experiments**

Repeat training with these inputs, keeping all other settings the same:
- RGB + NIR
- RGB + NIR + NDVI
- RGB + NIR + other vegetation indices, if you compute them

**3.4 Compare architectures**

Use the best input setting and try two or three lightweight encoders (for example, ResNet18, MobileNetV2, and EfficientNet-B0). Record accuracy and inference time on the same hardware.

**3.5 Run the cross-sensor test**

Train on RedEdge flights and test on Sequoia flights (or the reverse). Report the drop in performance and explain it in your discussion.

**3.6 Estimate herbicide savings**

From each predicted weed mask:
- Calculate the weed area.
- Compare the targeted spray area (weed pixels plus a small safety margin) with uniform spraying (the whole field).
- State the assumptions clearly in the paper.

**3.7 Work on Google Colab for GPU runs**

- Keep the code in your GitHub repository and clone it in Colab.
- Mount Google Drive and save checkpoints and CSV files there.
- Save after every epoch, in case the session disconnects.

### Phase 3 is done when

- Every experiment in the plan has a saved config, a results CSV, and a model checkpoint.
- The results are copied to `results/` and committed (not the models or data).

---

## Phase 4: Analysis and Figures

**Goal:** Turn raw results into tables and figures that support your paper's claims.

**Time:** About 1 week

### What you need to do

**4.1 Build the results tables**

Make one table per question:
- Baseline vs multispectral inputs (mIoU, weed precision and recall, F1)
- Architecture comparison (mIoU and inference time)
- Cross-sensor results
- Herbicide savings by flight

**4.2 Make qualitative figures**

For 3 to 5 representative frames, show side by side:
- RGB image
- Ground-truth label
- Model prediction

Include at least one frame where the model does well and one where it fails.

**4.3 Analyze errors**

Look at the failure cases and sort them into groups, for example:
- Very small weeds
- Shadows
- Weeds touching crop rows
- Edge of the field

Write one short paragraph for each group. These go into your Discussion section.

**4.4 Check the numbers**

Recalculate a few results by hand or with a second script. Mismatches are a sign of bugs.

### Phase 4 is done when

- You have the final tables and figures.
- You have a written list of failure patterns with examples.

---

## Phase 5: Writing and Submission

**Goal:** Produce a complete manuscript and submit it.

**Time:** 2 to 3 weeks

### What you need to do

**5.1 Choose the journal and get its template**

Check the journal's author guidelines. Download the LaTeX template, ideally from Overleaf.

**5.2 Write each section**

Follow this structure:

1. **Introduction:** The herbicide problem, what existing work does, and what this paper adds.
2. **Related Work:** Prior weed segmentation work, including WeedMap.
3. **Materials and Methods:**
   - Dataset description and the flight split
   - The label mapping you verified in Phase 1 (state the discrepancy with the README)
   - Model architectures and input channels
   - Training settings and evaluation metrics
4. **Experiments:** The experiments from Phase 3.
5. **Results:** Tables and figures from Phase 4.
6. **Discussion:** Failure analysis, cross-sensor drop, limitations of the savings estimate.
7. **Limitations:** Results are for sugar beet UAV data, savings are estimated not measured in the field, and swarm operation is not validated.
8. **Future Work:** Swarm coordination, real-time deployment, field trials.
9. **Conclusion**

**5.3 Write the abstract last**

Once everything else is final, write a short abstract that matches the results exactly.

**5.4 Prepare the code and data statement**

- Publish the repository on GitHub, with a README that explains how to reproduce the results.
- Cite the dataset, with DOI 10.3929/ethz-c-000788571, and cite Sa et al. (2018).

**5.5 Get supervisor review**

Share the draft and the repository. Revise based on feedback.

**5.6 Submit**

Check the journal's submission checklist, prepare the cover letter, and submit.

### Phase 5 is done when

- The manuscript is submitted, and the repository is public.

---

## Quick Reference

| Phase | Time | Main output |
|---|---|---|
| 1. Data verification | 1 to 2 days | Verified table for all flights, authors contacted |
| 2. Training pipeline | 2 to 3 days | `src/` code, tested on a small run |
| 3. Experiments | 2 to 3 weeks | Results CSVs and saved models |
| 4. Analysis | About 1 week | Tables, figures, failure analysis |
| 5. Writing | 2 to 3 weeks | Submitted manuscript and public code |

---

## Rules to Follow Throughout

- **Commit often,** but never commit `data/`, `models/`, or large result files.
- **Keep the notebook as a record,** and move reusable code into `src/`.
- **Fix random seeds** and write them into each config.
- **Record every decision** in `docs/` as you make it.
- **Don't train on a flight** until its label checks pass.
