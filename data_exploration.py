"""
data_exploration.py
Plant Disease Detector — Data Exploration
Run: python data_exploration.py
"""

import os
import json
from pathlib import Path
from collections import defaultdict

# ─── CONFIG ───────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "Data"
TRAIN_DIR  = DATA_DIR / "train"
VALID_DIR  = DATA_DIR / "valid"
OUTPUT_DIR = BASE_DIR / "exploration_output"
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

OUTPUT_DIR.mkdir(exist_ok=True)

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def count_images(split_dir: Path) -> dict:
    """Return {class_name: image_count} for a split directory."""
    counts = {}
    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        n = sum(1 for f in cls_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
        counts[cls_dir.name] = n
    return counts

def get_plant_name(cls_name: str) -> str:
    """Extract plant name from class label like 'Apple_scab' → 'Apple'."""
    return cls_name.split("_")[0]

# ─── COUNT ────────────────────────────────────────────────────────────────────
print("Counting images in train split...")
train_counts = count_images(TRAIN_DIR)

print("Counting images in valid split...")
valid_counts  = count_images(VALID_DIR)

all_classes = sorted(set(train_counts) | set(valid_counts))
num_classes  = len(all_classes)

total_train = sum(train_counts.values())
total_valid = sum(valid_counts.values())
total_all   = total_train + total_valid

# ─── PER-PLANT GROUPING ───────────────────────────────────────────────────────
plant_groups = defaultdict(list)
for cls in all_classes:
    plant_groups[get_plant_name(cls)].append(cls)

# ─── IMBALANCE ANALYSIS ───────────────────────────────────────────────────────
counts_list = [train_counts.get(c, 0) for c in all_classes]
min_count   = min(counts_list)
max_count   = max(counts_list)
avg_count   = total_train / num_classes
imbalance_ratio = max_count / max(min_count, 1)

min_cls = min(train_counts, key=train_counts.get)
max_cls = max(train_counts, key=train_counts.get)

# Classes with very few images (< 100)
low_classes  = {c: n for c, n in train_counts.items() if n < 100}
# Classes with very many images (> 10000)
high_classes = {c: n for c, n in train_counts.items() if n > 10000}

# ─── HEALTHY vs DISEASED ──────────────────────────────────────────────────────
healthy_classes  = [c for c in all_classes if "healthy" in c.lower()]
diseased_classes = [c for c in all_classes if "healthy" not in c.lower()]
healthy_train    = sum(train_counts.get(c, 0) for c in healthy_classes)
diseased_train   = sum(train_counts.get(c, 0) for c in diseased_classes)

# ─── PRINT REPORT ─────────────────────────────────────────────────────────────
SEP = "=" * 65

print(f"\n{SEP}")
print("  PLANT DISEASE DATASET — EXPLORATION REPORT")
print(SEP)
print(f"  Total classes     : {num_classes}")
print(f"  Train images      : {total_train:>10,}")
print(f"  Valid images      : {total_valid:>10,}")
print(f"  Total images      : {total_all:>10,}")
print(f"  Unique plants     : {len(plant_groups)}")
print(f"  Healthy classes   : {len(healthy_classes)}")
print(f"  Diseased classes  : {len(diseased_classes)}")
print(SEP)

print("\n  CLASS IMBALANCE")
print(f"  Min  images/class : {min_count:,}  ({min_cls})")
print(f"  Max  images/class : {max_count:,}  ({max_cls})")
print(f"  Avg  images/class : {avg_count:,.0f}")
print(f"  Imbalance ratio   : {imbalance_ratio:.1f}x")

if low_classes:
    print(f"\n  ⚠️  Classes with < 100 train images ({len(low_classes)}):")
    for c, n in sorted(low_classes.items(), key=lambda x: x[1]):
        print(f"     {c:<50} {n:>5}")

if high_classes:
    print(f"\n  📈 Classes with > 10,000 train images ({len(high_classes)}):")
    for c, n in sorted(high_classes.items(), key=lambda x: -x[1]):
        print(f"     {c:<50} {n:>7,}")

print(f"\n  HEALTHY vs DISEASED (train)")
print(f"  Healthy   : {healthy_train:>10,}  ({healthy_train/total_train*100:.1f}%)")
print(f"  Diseased  : {diseased_train:>10,}  ({diseased_train/total_train*100:.1f}%)")

print(f"\n  PLANTS COVERED ({len(plant_groups)})")
for plant, classes in sorted(plant_groups.items()):
    print(f"  {plant:<25} {len(classes):>2} classes")

print(f"\n  FULL CLASS LIST (train counts)")
print(f"  {'Class':<50} {'Train':>8}  {'Valid':>7}")
print(f"  {'-'*50} {'-'*8}  {'-'*7}")
for cls in all_classes:
    tr = train_counts.get(cls, 0)
    vl = valid_counts.get(cls, 0)
    print(f"  {cls:<50} {tr:>8,}  {vl:>7,}")

print(f"\n{SEP}")

# ─── SAVE JSON ────────────────────────────────────────────────────────────────
report = {
    "summary": {
        "num_classes": num_classes,
        "total_train": total_train,
        "total_valid": total_valid,
        "num_plants": len(plant_groups),
        "healthy_classes": len(healthy_classes),
        "diseased_classes": len(diseased_classes),
        "min_class": min_cls,
        "min_count": min_count,
        "max_class": max_cls,
        "max_count": max_count,
        "avg_count": round(avg_count, 1),
        "imbalance_ratio": round(imbalance_ratio, 1),
        "healthy_train_pct": round(healthy_train / total_train * 100, 1),
    },
    "low_count_classes": low_classes,
    "high_count_classes": high_classes,
    "plant_groups": {p: classes for p, classes in sorted(plant_groups.items())},
    "class_counts": {
        cls: {"train": train_counts.get(cls, 0), "valid": valid_counts.get(cls, 0)}
        for cls in all_classes
    },
}

out_path = OUTPUT_DIR / "exploration_report.json"
with open(out_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"\n✅ Report saved → {out_path}")
print("   Run this script anytime to re-check dataset stats.\n")
