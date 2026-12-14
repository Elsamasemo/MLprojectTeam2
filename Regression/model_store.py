import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")
STORE_DIR = Path(__file__).resolve().parent / "saved_models"

ZERO_RULE = "TotalNights == 0 OR ReservedRoomType == 'P' (applied by the backend)"


def model_dir(model_key, variant):
    return STORE_DIR / model_key / variant


def is_saved(model_key, variant):
    return (model_dir(model_key, variant) / "metadata.json").exists()


def load_variant_options():
    with open(DATA_DIR / "variant_options.json", encoding="utf-8") as file:
        return json.load(file)


def write_metadata(folder, metadata):
    with open(folder / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, default=str)


def write_manifest():
    rows = []
    for path in sorted(STORE_DIR.glob("*/*/metadata.json")):
        with open(path, encoding="utf-8") as file:
            metadata = json.load(file)
        rows.append({
            "model_key": path.parent.parent.name,
            "variant": metadata["variant"],
            "test_group": metadata.get("test_group"),
            "features": len(metadata["feature_columns"]),
            "n_trees": metadata["n_trees"],
        })
    manifest = pd.DataFrame(rows)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(STORE_DIR / "manifest.csv", index=False)
    return manifest