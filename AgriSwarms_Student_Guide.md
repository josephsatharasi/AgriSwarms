# AgriSwarms: Student Guide

This guide explains the AgriSwarms project from start to finish, and then shows how to set it up and run it on a student laptop.

---

## Part 1: What the project does (plain English)

A farm field has crops (the plants we want to keep) and weeds (unwanted plants that compete with the crop). Farmers usually spray herbicide over the whole field. This wastes chemicals, costs money, and harms the environment.

AgriSwarms asks one question: **Can a computer look at a drone photo and tell which pixels are soil, crop, or weed?**

If it can, a sprayer only needs to treat the weed areas and not the whole field.

### What the project does NOT do

- It does **not** spray anything. No sprayer, pump, or nozzle is connected.
- It does **not** fly a drone. It uses photos that were already taken.
- The "herbicide saving" number is an **estimate of area**, not a measurement of real chemical use.

Keep these points in mind when you write about the project. Spraying would be future work that needs hardware and field trials.

---

## Part 2: The end-to-end pipeline

```
Drone photos ──► Labels (soil/crop/weed) ──► Train a U-Net model ──► Test on a new flight
                                                                          │
Gradio demo ◄── Figures ◄── Spray-area estimate (savings) ◄───────────────┘
```

| Step | What happens | Main file |
|---|---|---|
| 1. Get data | Download the sugar beet drone images and their ground-truth maps | `data/raw/` |
| 2. Build labels | Turn the ground-truth map into one class per pixel | `src/dataset.py` |
| 3. Load images | Read the RGB image (and optionally other bands) for each frame | `src/dataset.py` |
| 4. Train | A U-Net (ResNet-18 encoder) learns to predict the class of each pixel | `src/train.py`, `src/config.py` |
| 5. Validate | After every epoch, measure accuracy on a validation flight | `src/train.py` |
| 6. Test | Measure accuracy on a flight the model has never seen | `src/evaluate.py` |
| 7. Estimate savings | Compare "spray only weed areas" against "spray everything" | `src/savings.py` |
| 8. Make figures | Create charts and example images for the report | `src/figures.py` |
| 9. Demo | Upload an image and see the colored prediction | `demo/app.py` |

### Step 1: Data

The dataset comes from the Autonomous Systems Lab (ASL) at ETH Zurich. It contains sugar beet fields photographed from a drone with a multispectral camera.

- Folders `000` to `004` are **RedEdge** flights. These are the flights used in this project.
- Each flight has:
  - `tile/RGB/`, `tile/NIR/`, `tile/NDVI/`, and other band folders with the images
  - `mask/` which marks areas to ignore (for example, the border or invalid pixels)
  - `groundtruth/` which holds the true labels, stored as special value codes

**Split by flight, not by random frames.** Frames from the same flight look very similar. If we split randomly, the model would see almost the same image in training and testing, and the score would be too high.

| Set | Flight | Purpose |
|---|---|---|
| Training | 000, 001, 002 | The model learns from these |
| Validation | 004 | Checked after each epoch to choose settings |
| Test | 003 | Used once at the end to report the final result |

### Step 2: Labels

The ground-truth file stores the classes as codes. `src/dataset.py` converts them:

| Code in ground truth | Class | Label number |
|---|---|---|
| 0 | Soil | 0 |
| 10000 | Crop | 1 |
| 2 | Weed | 2 |
| Masked area | Ignore | 255 |

The label 255 means "do not count this pixel." Training and scoring both skip it.

Images are padded from 360 rows to 384 rows, because the U-Net needs sizes that are multiples of 32. The padding is labelled 255, so it is ignored.

### Step 3: Input channels

The config file chooses which bands the model sees:

| Option | Channels | Notes |
|---|---|---|
| `["RGB"]` | 3 | The option used for the main run. Cheap and works with any normal camera |
| `["RGB", "NIR"]` | 4 | Adds near-infrared |
| `["RGB", "NIR", "NDVI"]` | 5 | Adds a vegetation index computed from the bands |

Each image is scaled to values between 0 and 1.

### Step 4: The model

- **Architecture:** U-Net with a ResNet-18 encoder, from the `segmentation-models-pytorch` library (version 0.6.0)
- **Weights:** started from random values (`weights=None`). This is an important point to explain: the model was not pretrained on ImageNet.
- **Loss:** CrossEntropyLoss with `ignore_index=255`
- **Optimizer:** Adam, learning rate 3e-4
- **Schedule:** cosine learning-rate decay over 25 epochs
- **Batch size:** 4
- **Random seed:** 42 (a second run uses seed 7 to check stability)

### Step 5 and 6: Measuring results

The main metric is **IoU** (Intersection over Union). For one class:

```
IoU = (pixels correctly predicted as that class) / (pixels that are that class in the prediction OR the truth)
```

A perfect model scores 1.0.

| Metric | Meaning |
|---|---|
| IoU crop | How well crop pixels are found |
| IoU weed | How well weed pixels are found. This is the hardest and most important one |
| IoU soil | How well soil pixels are found |
| mIoU | The average of the three IoU values |
| Weed precision | Of the pixels called weed, how many really are weed |
| Weed recall | Of the real weed pixels, how many were found |

Results are saved in `results/`. Each training run writes a CSV file, one row per epoch, named `{run name}_metrics.csv`.

### Step 7: Herbicide-saving estimate

For each test frame:

1. Take the predicted weed pixels.
2. Grow them by a margin of 5 pixels (`MARGIN_PX = 5`) to allow for small errors.
3. **Targeted spraying** = the grown weed area.
4. **Uniform spraying** = the whole valid field.
5. **Saving** = 1 − (targeted area ÷ uniform area).

The margin is there because real sprayers cannot hit a shape exactly. This is an area estimate only.

### Step 8: Figures

`src/figures.py` writes:

- `figures/validation_comparison.png` (bar chart comparing the training runs)
- `figures/test_per_frame.csv` (per-frame scores on the test flight)
- `figures/examples_best.png` and `figures/examples_worst.png` (image, truth, and prediction side by side)

### Step 9: Demo

`demo/app.py` runs a small web page built with Gradio. It has two tabs:

- **Test examples:** shows five test frames with the prediction overlaid. Crop is green and weed is red.
- **Upload a drone image:** upload your own photo. It is resized to 480 × 360. The page shows the spray share, the estimated saving, and the weed pixel count.

---

## Part 3: Setting up on a student laptop

### What you need

- Windows, macOS, or Linux
- Python 3.10 to 3.12 (the project was developed with Python 3.12)
- 16 GB RAM is enough for running the demo and testing. **Training the full model on a laptop CPU takes many hours.** Use Google Colab (free GPU) for training.
- Git and a GitHub account
- About 2 GB of free disk space for the dataset and environment
- Internet access for the first download

### Option A: Run the demo and test only (recommended for laptops)

You do not need to train the model yourself. You need:

1. The code (from GitHub)
2. The trained model file `rgb_lr3e4_epoch25.pt` (from the instructor or the project Google Drive)
3. The test flight images (for the "Test examples" tab). You can skip this and use only the upload tab.

### Option B: Train on your laptop (slow, for small checks only)

Use the smoke-test settings in Part 4 step 9. Full training is best done in Colab (Part 5).

---

### Step-by-step setup (Windows)

Open **PowerShell** in the folder where you want the project, for example `C:\Users\<you>\Desktop\AI Projects`.

**1. Clone the code**

```powershell
git clone https://github.com/josephsatharasi/AgriSwarms.git
cd AgriSwarms
```

If you see "git is not recognized", install Git for Windows first (https://git-scm.com).

**2. Create a virtual environment**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Your prompt should now start with `(.venv)`. Always activate it before running anything.

If PowerShell blocks activation, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**3. Install PyTorch (CPU version)**

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**4. Install the other packages**

```powershell
pip install segmentation-models-pytorch==0.6.0 numpy pillow scipy pandas matplotlib gradio
```

If the repository has a `requirements.txt`, you can use `pip install -r requirements.txt` instead.

**5. Check the installation**

```powershell
python -c "import torch, segmentation_models_pytorch as smp, gradio; print('All imports OK', torch.__version__)"
```

You should see `All imports OK` followed by a version number.

**6. Get the data (only if you need the test examples or want to train)**

1. Download the RedEdge tile data (about 637 MB) from the dataset page given by your instructor. The official ASL documentation lists it as "RedEdge tile data 000–004".
2. Extract the zip file.
3. Make sure the folders are named `000` to `004` (not `__MACOSX`). Delete any `__MACOSX` folder. It is created when a zip is made on a Mac, and it breaks the code.
4. Place the data here:

```
AgriSwarms/
└── data/
    └── raw/
        └── Tiles/
            └── RedEdge/
                ├── 000/
                │   ├── tile/   (RGB, NIR, NDVI, ... folders)
                │   ├── mask/
                │   └── groundtruth/
                ├── 001/
                ├── 002/
                ├── 003/
                └── 004/
```

**7. Put the trained model in place**

Create a `models` folder in the project root and copy the checkpoint into it:

```
AgriSwarms/
└── models/
    └── rgb_lr3e4_epoch25.pt
```

**8. Run the demo**

```powershell
python demo\app.py
```

Open the link shown in the terminal, usually `http://127.0.0.1:7860`. Stop the app with `Ctrl + C`.

If port 7860 is busy, close the other program that uses it, or change the port at the bottom of `demo/app.py`.

**9. (Optional) Smoke test: a quick training check on the laptop**

This uses 10% of the data and 2 epochs. It proves the pipeline works. It does not give a good model.

In `src/config.py`, set:

```python
CFG = {
    "name": "smoke_rgb",
    "sensor": "RedEdge",
    "channels": ["RGB"],
    "train_flights": ["000"],
    "val_flights": ["000"],
    "encoder": "resnet18",
    "weights": None,
    "lr": 3e-4,
    "batch_size": 4,
    "epochs": 2,
    "seed": 42,
    "subset_frac": 0.1,
}
```

Then run:

```powershell
python src\train.py
```

Expect a few minutes on a laptop. Check that `results\smoke_rgb_metrics.csv` appears. Restore `src/config.py` to the full settings before any real run.

---

### macOS / Linux equivalents

Use `source .venv/bin/activate` instead of `.venv\Scripts\activate`, and `python3` instead of `python`. Use `/` instead of `\` in paths. Everything else is the same.

---

## Part 4: Running the full pipeline on a laptop (CPU)

Work through these in order. Each step creates files the next step needs.

| Order | Command | Output |
|---|---|---|
| 1 | Check the data folders exist (Part 3, step 6) | Folders `000`–`004` |
| 2 | `python src\train.py` (after the config is set to the full run) | `models\rgb_lr3e4_epoch25.pt`, `results\rgb_lr3e4_metrics.csv` |
| 3 | `python src\evaluate.py` | Test scores printed, `results\test_flight003_rgb.csv` |
| 4 | `python src\savings.py` | `results\savings_flight003_rgb.csv` |
| 5 | `python src\figures.py` | `figures\` folder with PNGs and CSVs |
| 6 | `python demo\app.py` | Web demo |

**Before step 3:** open `src/evaluate.py` and check the checkpoint path. The file was written for Google Drive. On your laptop, change it to your local path:

```python
CKPT = "models/rgb_lr3e4_epoch25.pt"
```

Keep `CHANNELS = ["RGB"]` in `evaluate.py`. If you train with a different channel setting, the checkpoint and this value must match, or you will get a "size mismatch" error.

**Before step 2 on a laptop:** training 25 epochs on the full data takes many hours on CPU. Use Colab (Part 5) for this step, then copy the checkpoint and CSV back to your laptop.

---

## Part 5: Training on Google Colab (GPU)

Colab gives a free GPU (usually a Tesla T4). This is how the main model was trained.

### One-time setup

1. Put the data in Google Drive at `MyDrive/AgriSwarms/data/raw/Tiles/RedEdge/`.
2. Create `MyDrive/AgriSwarms/outputs/models/` and `MyDrive/AgriSwarms/outputs/results/`.

### Every session

Each new Colab session starts empty. Repeat these steps every time.

**Cell 1: Check the GPU**

```python
!nvidia-smi
```

**Cell 2: Mount Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell 3: Clone the code and install packages**

```python
!rm -rf /content/AgriSwarms
!git clone https://github.com/josephsatharasi/AgriSwarms.git /content/AgriSwarms
%cd /content/AgriSwarms
!pip install -q segmentation-models-pytorch==0.6.0
```

Check that the clone worked. A missing folder causes "No such file" errors later.

```python
!ls /content/AgriSwarms/src
```

**Cell 4: Link the data**

```python
import os
os.makedirs('/content/AgriSwarms/data/raw', exist_ok=True)
if os.path.islink('/content/AgriSwarms/data/raw/Tiles'):
    os.remove('/content/AgriSwarms/data/raw/Tiles')
os.symlink('/content/drive/MyDrive/AgriSwarms/data/raw/Tiles',
           '/content/AgriSwarms/data/raw/Tiles')
```

**Cell 5: Train**

```python
!python src/train.py
```

Watch the per-epoch lines (loss, mIoU, crop IoU, weed IoU). The checkpoints and CSV files are written straight to Drive.

**Cell 6: Test**

```python
!python src/evaluate.py
!python src/savings.py
!python src/figures.py
```

### Common Colab problems

| Problem | Fix |
|---|---|
| "Cannot connect to GPU backend" | You have hit the free usage limit. Wait some hours, or use Kaggle Notebooks (also free, with GPU) |
| `ModuleNotFoundError: segmentation_models_pytorch` | Run the `pip install` cell again. Packages must be installed in every new session |
| `No such file: src/train.py` | The clone failed. Run Cell 3 again and check with `ls` |
| Old code runs after you changed a file | Push your change to GitHub, then clone again (Cell 3) |
| `size mismatch for encoder.conv1.weight` | The channel setting in `evaluate.py` does not match the checkpoint. Use the same channels as training |

---

## Part 6: Git basics for students

Use Git to save and share your work.

```powershell
git status                 # see what changed
git add .                  # stage all changes
git commit -m "Describe what you changed"
git push                   # send to GitHub
```

Do **not** commit these files. They are large, private, or can be recreated:

- `.venv/`
- `data/` (the dataset)
- `models/*.pt` (large model files)
- Any file with passwords or API keys

Check that a `.gitignore` file lists these folders before you commit.

---

## Part 7: Glossary

| Term | Simple meaning |
|---|---|
| Semantic segmentation | Labelling every pixel of an image with a class |
| U-Net | A neural network shaped like a "U" that outputs a label map the same size as the input |
| Encoder (ResNet-18) | The part of the network that finds patterns in the image |
| Epoch | One full pass through the training data |
| Checkpoint (`.pt`) | A saved copy of the trained model |
| Validation set | Data used to choose settings during training |
| Test set | Data used once at the end to report the final result |
| IoU | Overlap score between the prediction and the truth (1.0 is perfect) |
| NIR | Near-infrared light, invisible to the eye, reflected strongly by plants |
| NDVI | A plant health index computed from red and near-infrared light |
| Ground truth | The correct answer, made by people or by a reliable method |
| Gradio | A Python library that builds a simple web page for a model |

---

## Part 8: Troubleshooting on the laptop

| Error or symptom | Likely cause and fix |
|---|---|
| `python` is not recognised | Install Python from python.org and tick "Add to PATH" |
| `ModuleNotFoundError` | The virtual environment is not active. Run `.venv\Scripts\activate` |
| `FileNotFoundError: models\rgb_lr3e4_epoch25.pt` | The checkpoint is not in the `models` folder. Copy it there |
| Demo window does not open | Open `http://127.0.0.1:7860` manually. Wait for the "Running on local URL" line |
| Demo starts very slowly, or you see `KeyboardInterrupt` | The first import of PyTorch can take a minute. Wait, or run it again |
| Port already in use | Close the other program, or change the port in `demo/app.py` |
| Data loader finds extra folders or fails on a flight | Delete any `__MACOSX` folder inside the data |
| Training is extremely slow | Expected on a CPU. Use Colab, or the smoke test |
| Out of memory during training | Lower `batch_size` in `src/config.py` to 2 |
| Predictions look blank or wrong | Check that the checkpoint and the channel setting match |

---

## Part 9: Checklist for a student

- [ ] Git and Python installed
- [ ] Repository cloned
- [ ] Virtual environment created and active
- [ ] PyTorch and other packages installed; import check passes
- [ ] Data folders `000`–`004` placed correctly (if needed)
- [ ] Model checkpoint in `models/` (if running the demo)
- [ ] `python demo\app.py` opens in the browser
- [ ] Results are read from `results/` and `figures/`, not typed in from memory
- [ ] Report says the system **recognises** weeds and estimates spray area. It does **not** spray.

---

## Part 10: Words to avoid in your report

| Avoid | Use instead |
|---|---|
| "The system sprays weeds" | "The system identifies weed areas that a sprayer would target" |
| "The model saves 90% of herbicide" | "The estimated area saving under the study's assumptions is X%" |
| "Works in real fields" | "Tested offline on images from one sugar beet dataset" |
| "Better than all existing systems" | "Differs from commercial systems in cost, hardware, and scope" |

Always state your numbers from the files in `results/` and `figures/`.



Your steps (once)

Copy the trained model from Google Drive to your laptop. It's at MyDrive/AgriSwarms/outputs/models/rgb_lr3e4_epoch25.pt. Save it as AgriSwarms\models\rgb_lr3e4_epoch25.pt, creating the models folder if needed.
Make the zip, leaving out the large or machine-specific folders. Run this in PowerShell from the folder that contains AgriSwarms:
powershell
tar -a -c -f AgriSwarms_student.zip --exclude=AgriSwarms\.venv --exclude=AgriSwarms\__pycache__ --exclude=AgriSwarms\.git --exclude=AgriSwarms\data AgriSwarms
Share AgriSwarms_student.zip.

What each student does

Unzip it to a folder such as Desktop\AI Projects\AgriSwarms.
Open PowerShell in that folder and run:
powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install segmentation-models-pytorch==0.6.0 numpy pillow scipy pandas matplotlib gradio
python demo\app.py
Open http://127.0.0.1:7860 in the browser.

Students can't use the "Test examples" tab without the dataset. Use the "Upload a drone image" tab instead. If the test tab shows an error, that's expected without the data, so tell students to use the upload tab.