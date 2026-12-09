CFG = {
    "name": "rgb_baseline",            # used for output file names
    "sensor": "RedEdge",
    "channels": ["RGB"],               # next runs: ["RGB", "NIR"], ["RGB", "NIR", "NDVI"]
    "train_flights": ["000", "001", "002"],
    "val_flights": ["004"],            # model selection only
    # Test flight 003 is NOT listed here. Use it once, at the end, with the chosen settings.
    "encoder": "resnet18",
    "weights": None,                   # None keeps all input sets comparable
    "lr": 1e-3,
    "batch_size": 4,
    "epochs": 25,
    "seed": 42,
    "subset_frac": 1.0,                # use all valid frames
}