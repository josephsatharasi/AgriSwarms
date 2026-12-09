CFG = {
    "name": "smoke_rgb",          # used for output file names
    "sensor": "RedEdge",
    "channels": ["RGB"],          # later: ["RGB", "NIR"], ["RGB", "NIR", "NDVI"]
    "train_flights": ["000"],     # smoke test only; real split comes from Phase 3
    "val_flights": ["000"],       # same flight for the smoke test only
    "encoder": "resnet18",
    "weights": None,              # None = no download; try "imagenet" later for RGB
    "lr": 1e-3,
    "batch_size": 4,
    "epochs": 2,
    "seed": 42,
    "subset_frac": 0.1,           # use 10% of frames to test the pipeline quickly
}