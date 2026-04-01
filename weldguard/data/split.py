"""Create reproducible train/val split by config group."""
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from weldguard.config import SEED, ARTIFACTS_DIR, SPLITS_DIR


def create_split(manifest: pd.DataFrame, val_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by config folder to prevent leakage. Stratified by defect code."""
    np.random.seed(SEED)

    # Group by config folder — all runs in same config stay together
    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=SEED)
    train_idx, val_idx = next(gss.split(manifest, manifest["raw_code"], groups=manifest["config"]))

    train_df = manifest.iloc[train_idx].reset_index(drop=True)
    val_df = manifest.iloc[val_idx].reset_index(drop=True)

    # Print split stats
    print(f"\n{'='*60}")
    print(f"TRAIN/VAL SPLIT")
    print(f"{'='*60}")
    print(f"Train: {len(train_df)} runs ({len(train_df.config.unique())} configs)")
    print(f"Val:   {len(val_df)} runs ({len(val_df.config.unique())} configs)")

    print(f"\nTrain label distribution:")
    for code in sorted(train_df.raw_code.unique()):
        print(f"  {code}: {(train_df.raw_code == code).sum()}")

    print(f"\nVal label distribution:")
    for code in sorted(val_df.raw_code.unique()):
        print(f"  {code}: {(val_df.raw_code == code).sum()}")

    # Save
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    print(f"\nSaved to {SPLITS_DIR}/")

    return train_df, val_df


if __name__ == "__main__":
    manifest = pd.read_csv(ARTIFACTS_DIR / "manifest.csv")
    create_split(manifest)
