"""
1_preprocess.py
Plant Disease Detector — Preprocessing (Config-based, no file copying)

Creates Data/class_config.json which training script uses directly.
Fixes:
  1. Class name mismatches (case/spacing)
  2. Caps Guava & overrepresented classes at MAX_PER_CLASS (random sample list)
  3. Merges train+valid class names into single canonical set

Run: python 1_preprocess.py
"""

import os
import json
import random
from pathlib import Path

# ─── CONFIG ───────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
TRAIN_DIR     = BASE_DIR / "Data" / "train"
VALID_DIR     = BASE_DIR / "Data" / "valid"
OUT_CONFIG    = BASE_DIR / "Data" / "class_config.json"
MAX_PER_CLASS = 5000     # cap for train (overrepresented classes)
SEED          = 42
IMG_EXTS      = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)

def normalize(name: str) -> str:
    return name.lower().strip().replace(" ", "_")

def list_images(folder: Path) -> list:
    return sorted([
        str(f) for f in folder.iterdir()
        if f.suffix.lower() in IMG_EXTS
    ])

# ─── COLLECT CLASSES ──────────────────────────────────────────────────────────
train_dirs = {d.name: d for d in TRAIN_DIR.iterdir() if d.is_dir()}
valid_dirs = {d.name: d for d in VALID_DIR.iterdir() if d.is_dir()}

# Build canonical map: normalized_key → canonical_name (train wins)
canonical = {}
for name in sorted(train_dirs):
    key = normalize(name)
    if key not in canonical:
        canonical[key] = name
for name in sorted(valid_dirs):
    key = normalize(name)
    if key not in canonical:
        canonical[key] = name

print(f"\nTotal canonical classes: {len(canonical)}")

# ─── DETECT MISMATCHES ────────────────────────────────────────────────────────
print("\n=== CLASS NAME MISMATCHES ===")
mismatches = []
for name in list(valid_dirs) + list(train_dirs):
    canon = canonical[normalize(name)]
    if canon != name:
        mismatches.append((name, canon))
        print(f"  '{name}'  →  '{canon}'")
if not mismatches:
    print("  None found.")

# ─── BUILD CONFIG ─────────────────────────────────────────────────────────────
config = {
    "canonical_classes": [],  # ordered list — used as class index
    "train": {},              # canonical_name → [image_paths]
    "valid": {},              # canonical_name → [image_paths]
    "max_per_class": MAX_PER_CLASS,
    "seed": SEED,
}

all_canonical_names = sorted(canonical.values())
config["canonical_classes"] = all_canonical_names

print("\n=== BUILDING IMAGE LISTS ===")
capped = []

for canon in all_canonical_names:
    norm_key = normalize(canon)

    # ── TRAIN ──
    # Find matching train folder (may differ in case/spacing)
    train_match = None
    for orig, path in train_dirs.items():
        if normalize(orig) == norm_key:
            train_match = path
            break

    if train_match:
        imgs = list_images(train_match)
        if len(imgs) > MAX_PER_CLASS:
            imgs = random.sample(imgs, MAX_PER_CLASS)
            capped.append((canon, len(imgs)))
        config["train"][canon] = imgs
    else:
        config["train"][canon] = []

    # ── VALID ──
    valid_match = None
    for orig, path in valid_dirs.items():
        if normalize(orig) == norm_key:
            valid_match = path
            break

    if valid_match:
        config["valid"][canon] = list_images(valid_match)
    else:
        config["valid"][canon] = []

# ─── STATS ────────────────────────────────────────────────────────────────────
total_train = sum(len(v) for v in config["train"].values())
total_valid = sum(len(v) for v in config["valid"].values())

counts = [(c, len(config["train"][c])) for c in all_canonical_names]
counts.sort(key=lambda x: x[1])
min_cls, min_n = counts[0]
max_cls, max_n = counts[-1]
low = [(c, n) for c, n in counts if 0 < n < 100]
empty_train = [(c, n) for c, n in counts if n == 0]

print("\n" + "=" * 60)
print("  PREPROCESSING COMPLETE")
print("=" * 60)
print(f"  Canonical classes : {len(all_canonical_names)}")
print(f"  Train images      : {total_train:,}")
print(f"  Valid images      : {total_valid:,}")
print(f"  Max/class cap     : {MAX_PER_CLASS:,}")
print(f"  Min class (train) : {min_n}  ({min_cls})")
print(f"  Max class (train) : {max_n}  ({max_cls})")

if capped:
    print(f"\n  📉 Capped classes ({len(capped)}):")
    for c, n in capped:
        print(f"     {c}")

if low:
    print(f"\n  ⚠️  Low-count classes < 100 ({len(low)}):")
    for c, n in low:
        print(f"     {c:<50} {n}")

if empty_train:
    print(f"\n  ❌ No train images ({len(empty_train)}):")
    for c, n in empty_train:
        print(f"     {c}")

# ─── SAVE ─────────────────────────────────────────────────────────────────────
with open(OUT_CONFIG, "w") as f:
    json.dump(config, f, indent=2)

print(f"\n✅ Config saved → {OUT_CONFIG}")
print("   Run: python 2_train.py\n")
