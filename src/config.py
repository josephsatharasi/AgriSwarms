CFG = {
    "name": "rgbnirndvi_lr3e4",
    "sensor": "RedEdge",
    "channels": ["RGB", "NIR", "NDVI"],
    "train_flights": ["000", "001", "002"],
    "val_flights": ["004"],
    # Test flight 003 is NOT listed here. Use it once, at the end, with the chosen settings.
    "encoder": "resnet18",
    "weights": None,
    "lr": 3e-4,
    "batch_size": 4,
    "epochs": 25,
    "seed": 42,
    "subset_frac": 1.0,
}