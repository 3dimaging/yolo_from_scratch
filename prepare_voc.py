"""
prepare_voc.py
==============
Downloads Pascal VOC 2007 (and optionally 2012), extracts it,
parses all XML annotations, and writes train.csv / val.csv / test.csv
ready for use with VOCDataset.

Usage:
    python prepare_voc.py                        # VOC 2007 only
    python prepare_voc.py --year 2012            # VOC 2012 only
    python prepare_voc.py --year 2007+2012       # combined (common setup)
    python prepare_voc.py --data_dir ./my_data   # custom output dir

Output layout:
    data/
    ├── images/          ← all JPEGs (symlinked or copied)
    ├── train.csv
    ├── val.csv
    └── test.csv         ← 2007 test split only
"""

from __future__ import annotations
import os
import csv
import shutil
import argparse
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


# ---------------------------------------------------------------------------
# VOC download URLs
# ---------------------------------------------------------------------------
VOC_URLS = {
    "2007_trainval": "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
    "2007_test":     "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
    "2012_trainval": "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
}

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird",  "boat",      "bottle",
    "bus",       "car",     "cat",   "chair",     "cow",
    "diningtable","dog",    "horse", "motorbike", "person",
    "pottedplant","sheep",  "sofa",  "train",     "tvmonitor",
]


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _progress_hook(count, block_size, total_size):
    downloaded = count * block_size
    pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
    bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
    print(f"\r  [{bar}] {pct:5.1f}%  {downloaded/1e6:.1f}/{total_size/1e6:.1f} MB",
          end="", flush=True)


def download_and_extract(url: str, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname = url.split("/")[-1]
    tar_path = dest_dir / fname

    if not tar_path.exists():
        print(f"\nDownloading {fname} …")
        try:
            urllib.request.urlretrieve(url, tar_path, reporthook=_progress_hook)
            print()
        except Exception as e:
            print(f"\n  ✗ Download failed: {e}")
            print(f"    Please download manually from:\n    {url}")
            print(f"    and place the .tar file at: {tar_path}")
            raise
    else:
        print(f"  ✓ Already downloaded: {fname}")

    # Check if already extracted
    extract_marker = dest_dir / (fname + ".extracted")
    if not extract_marker.exists():
        print(f"  Extracting {fname} …", end=" ", flush=True)
        with tarfile.open(tar_path) as tf:
            tf.extractall(dest_dir)
        extract_marker.touch()
        print("done")
    else:
        print(f"  ✓ Already extracted: {fname}")


# ---------------------------------------------------------------------------
# XML annotation parser
# ---------------------------------------------------------------------------

def parse_voc_xml(xml_path: Path) -> list[dict]:
    """
    Parse a single VOC annotation XML file.

    Returns list of dicts:
        {filename, width, height, class, xmin, ymin, xmax, ymax, difficult}
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename")
    size     = root.find("size")
    width    = int(size.findtext("width"))
    height   = int(size.findtext("height"))

    records = []
    for obj in root.findall("object"):
        cls       = obj.findtext("name")
        difficult = int(obj.findtext("difficult") or 0)
        bndbox    = obj.find("bndbox")
        xmin = int(float(bndbox.findtext("xmin")))
        ymin = int(float(bndbox.findtext("ymin")))
        xmax = int(float(bndbox.findtext("xmax")))
        ymax = int(float(bndbox.findtext("ymax")))

        # Skip classes not in our list
        if cls not in VOC_CLASSES:
            continue

        records.append({
            "filename":  filename,
            "width":     width,
            "height":    height,
            "class":     cls,
            "xmin":      xmin,
            "ymin":      ymin,
            "xmax":      xmax,
            "ymax":      ymax,
            "difficult": difficult,
        })

    return records


# ---------------------------------------------------------------------------
# Build CSV for one VOC split
# ---------------------------------------------------------------------------

def build_split_records(
    voc_root:        Path,
    split_file:      Path,
    skip_difficult:  bool = True,
) -> list[dict]:
    """
    Read a VOC ImageSets split file and return all annotation records.

    Args:
        voc_root   : path to VOCdevkit/VOC20XX/
        split_file : e.g. ImageSets/Main/train.txt
        skip_difficult : if True, skip objects with difficult=1
    """
    ann_dir = voc_root / "Annotations"
    records = []

    with open(split_file) as f:
        img_ids = [line.strip() for line in f if line.strip()]

    for img_id in img_ids:
        xml_path = ann_dir / f"{img_id}.xml"
        if not xml_path.exists():
            continue
        for rec in parse_voc_xml(xml_path):
            if skip_difficult and rec["difficult"]:
                continue
            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Collect images into a flat images/ dir
# ---------------------------------------------------------------------------

def collect_images(voc_roots: list[Path], images_out: Path, use_symlinks: bool = True):
    """
    Copy (or symlink) all JPEGs from VOC JPEGImages/ into a single flat dir.
    """
    images_out.mkdir(parents=True, exist_ok=True)
    count = 0
    for voc_root in voc_roots:
        src_dir = voc_root / "JPEGImages"
        if not src_dir.exists():
            continue
        for jpg in src_dir.glob("*.jpg"):
            dst = images_out / jpg.name
            if dst.exists():
                continue
            if use_symlinks:
                try:
                    dst.symlink_to(jpg.resolve())
                except OSError:
                    shutil.copy2(jpg, dst)
            else:
                shutil.copy2(jpg, dst)
            count += 1
    print(f"  ✓ Collected {count} images → {images_out}")


# ---------------------------------------------------------------------------
# Write CSV
# ---------------------------------------------------------------------------

CSV_FIELDS = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]

def write_csv(records: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    # Count unique images
    unique_imgs = len({r["filename"] for r in records})
    print(f"  ✓ {out_path.name:12s}  {len(records):6,} boxes  across {unique_imgs:5,} images")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def print_stats(records: list[dict], split_name: str):
    from collections import Counter
    cls_counts = Counter(r["class"] for r in records)
    print(f"\n  {split_name} class distribution:")
    for cls in VOC_CLASSES:
        bar = "▪" * (cls_counts[cls] // 50)
        print(f"    {cls:15s} {cls_counts[cls]:5,}  {bar}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    data_dir  = Path(args.data_dir)
    raw_dir   = data_dir / "_raw"          # tars + extracted VOCdevkit
    images_dir = data_dir / "images"

    years = args.year.split("+")

    # ----------------------------------------------------------------
    # 1. Download & extract
    # ----------------------------------------------------------------
    print("\n=== Step 1: Download ===")
    for year in years:
        download_and_extract(VOC_URLS[f"{year}_trainval"], raw_dir)
    if "2007" in years:
        download_and_extract(VOC_URLS["2007_test"], raw_dir)

    # ----------------------------------------------------------------
    # 2. Locate VOC roots
    # ----------------------------------------------------------------
    voc_roots = {
        year: raw_dir / "VOCdevkit" / f"VOC{year}"
        for year in years
    }
    for year, root in voc_roots.items():
        if not root.exists():
            raise FileNotFoundError(f"Expected VOC root not found: {root}")
        print(f"  ✓ VOC{year} root: {root}")

    # ----------------------------------------------------------------
    # 3. Build splits
    # ----------------------------------------------------------------
    print("\n=== Step 2: Build CSV splits ===")

    train_records: list[dict] = []
    val_records:   list[dict] = []

    for year, voc_root in voc_roots.items():
        sets_dir = voc_root / "ImageSets" / "Main"

        train_file = sets_dir / "train.txt"
        val_file   = sets_dir / "val.txt"

        if train_file.exists():
            recs = build_split_records(voc_root, train_file, args.skip_difficult)
            print(f"  VOC{year} train: {len(recs):,} boxes")
            train_records.extend(recs)

        if val_file.exists():
            recs = build_split_records(voc_root, val_file, args.skip_difficult)
            print(f"  VOC{year} val  : {len(recs):,} boxes")
            val_records.extend(recs)

    # Test split (2007 only)
    test_records: list[dict] = []
    if "2007" in voc_roots:
        test_file = voc_roots["2007"] / "ImageSets" / "Main" / "test.txt"
        if test_file.exists():
            test_records = build_split_records(
                voc_roots["2007"], test_file, args.skip_difficult
            )
            print(f"  VOC2007 test  : {len(test_records):,} boxes")

    # ----------------------------------------------------------------
    # 4. Write CSVs
    # ----------------------------------------------------------------
    print("\n=== Step 3: Write CSVs ===")
    write_csv(train_records, data_dir / "train.csv")
    write_csv(val_records,   data_dir / "val.csv")
    if test_records:
        write_csv(test_records, data_dir / "test.csv")

    # ----------------------------------------------------------------
    # 5. Collect images
    # ----------------------------------------------------------------
    print("\n=== Step 4: Collect images ===")
    collect_images(list(voc_roots.values()), images_dir,
                   use_symlinks=not args.copy_images)

    # ----------------------------------------------------------------
    # 6. Stats
    # ----------------------------------------------------------------
    if args.stats:
        print_stats(train_records, "train")
        print_stats(val_records,   "val")

    # ----------------------------------------------------------------
    # Done
    # ----------------------------------------------------------------
    print(f"""
=== Done! ===
  Train  : {data_dir / 'train.csv'}
  Val    : {data_dir / 'val.csv'}
  Test   : {data_dir / 'test.csv'}
  Images : {images_dir}

Next step — start training:

  python train.py \\
    --train_csv {data_dir / 'train.csv'} \\
    --val_csv   {data_dir / 'val.csv'} \\
    --img_dir   {images_dir} \\
    --epochs 135 --batch_size 16
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download & prepare Pascal VOC for YOLO training"
    )
    parser.add_argument(
        "--year", default="2007",
        choices=["2007", "2012", "2007+2012"],
        help="VOC year(s) to use (default: 2007)"
    )
    parser.add_argument(
        "--data_dir", default="data",
        help="Root output directory (default: data/)"
    )
    parser.add_argument(
        "--skip_difficult", action="store_true", default=True,
        help="Skip objects marked as 'difficult' (default: True)"
    )
    parser.add_argument(
        "--no_skip_difficult", dest="skip_difficult", action="store_false",
        help="Include 'difficult' objects"
    )
    parser.add_argument(
        "--copy_images", action="store_true", default=False,
        help="Copy images instead of symlinking (safer on Windows)"
    )
    parser.add_argument(
        "--stats", action="store_true", default=False,
        help="Print per-class box counts after building CSVs"
    )
    main(parser.parse_args())
