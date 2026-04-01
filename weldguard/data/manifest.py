"""Build dataset manifest by scanning folder structure."""
import pandas as pd
from pathlib import Path
from collections import Counter

from weldguard.config import (
    GOOD_WELD_DIR, DEFECT_WELD_DIR, DEFECT_LABELS,
    ARTIFACTS_DIR,
)


def build_manifest() -> pd.DataFrame:
    """Walk good_weld/ and defect-weld/ to build a labeled manifest."""
    records = []
    errors = []

    for root_name, root_path in [("good_weld", GOOD_WELD_DIR), ("defect-weld", DEFECT_WELD_DIR)]:
        if not root_path.exists():
            print(f"WARNING: {root_path} does not exist")
            continue

        for config in sorted(root_path.iterdir()):
            if not config.is_dir() or config.name in ("wave_files", ".DS_Store"):
                continue

            for run in sorted(config.iterdir()):
                if not run.is_dir() or run.name == "images":
                    continue

                run_id = run.name
                parts = run_id.split("-")
                if len(parts) < 5:
                    errors.append(f"BAD RUN_ID FORMAT: {run}")
                    continue

                raw_code = parts[-1]
                if raw_code not in DEFECT_LABELS:
                    errors.append(f"UNKNOWN CODE {raw_code}: {run}")
                    continue

                # Cross-check
                if root_name == "good_weld" and raw_code != "00":
                    errors.append(f"good_weld has non-00 code: {run_id}")
                if root_name == "defect-weld" and raw_code == "00":
                    errors.append(f"defect-weld has code 00: {run_id}")

                csv_path = run / f"{run_id}.csv"
                flac_path = run / f"{run_id}.flac"
                avi_path = run / f"{run_id}.avi"
                img_dir = run / "images"
                img_files = sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []

                record = {
                    "run_id": run_id,
                    "root": root_name,
                    "config": config.name,
                    "raw_code": raw_code,
                    "label_name": DEFECT_LABELS[raw_code],
                    "is_defect": int(raw_code != "00"),
                    "csv_path": str(csv_path),
                    "flac_path": str(flac_path),
                    "avi_path": str(avi_path),
                    "image_dir": str(img_dir),
                    "num_images": len(img_files),
                    "csv_exists": csv_path.exists(),
                    "flac_exists": flac_path.exists(),
                    "avi_exists": avi_path.exists(),
                    "images_exist": len(img_files) > 0,
                }
                records.append(record)

    df = pd.DataFrame(records)

    # Print summary
    print(f"\n{'='*60}")
    print(f"DATASET MANIFEST")
    print(f"{'='*60}")
    print(f"Total runs: {len(df)}")
    print(f"\nLabel distribution:")
    for code in sorted(df.raw_code.unique()):
        count = (df.raw_code == code).sum()
        name = DEFECT_LABELS.get(code, "?")
        print(f"  {code} ({name}): {count}")
    print(f"\nBinary split: {(df.is_defect == 0).sum()} good vs {(df.is_defect == 1).sum()} defect")
    print(f"\nFile completeness:")
    print(f"  CSV:    {df.csv_exists.sum()}/{len(df)}")
    print(f"  FLAC:   {df.flac_exists.sum()}/{len(df)}")
    print(f"  AVI:    {df.avi_exists.sum()}/{len(df)}")
    print(f"  Images: {df.images_exist.sum()}/{len(df)}")

    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
    else:
        print(f"\nNo errors — all files valid.")

    # Save
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "manifest.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")

    return df


if __name__ == "__main__":
    build_manifest()
