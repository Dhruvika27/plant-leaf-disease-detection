"""
2_train.py  —  Plant Disease Detector Training
Run: python 2_train.py
"""

import os, json, time, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "Data" / "class_config.json"
SAVE_DIR    = BASE_DIR / "models"
IMG_SIZE    = 224
BATCH       = 96         # 8GB GPU: 96 safe with AMP (only 1.1GB used at batch=32)
WORKERS     = 4          # Windows safe inside __main__ guard
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STAGES = [
    {"name": "Stage1_Head",    "epochs": 3,  "lr": 2e-3,  "unfreeze": 0},
    {"name": "Stage2_Partial", "epochs": 5,  "lr": 5e-4,  "unfreeze": 40},
    {"name": "Stage3_Full",    "epochs": 7,  "lr": 1e-4,  "unfreeze": 9999},
]

SAVE_DIR.mkdir(exist_ok=True)

# ─── DATASET ──────────────────────────────────────────────────────────────────
class PlantDataset(Dataset):
    def __init__(self, config, split, transform=None):
        self.transform    = transform
        self.classes      = config["canonical_classes"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for cls in self.classes:
            idx = self.class_to_idx[cls]
            for path in config[split].get(cls, []):
                self.samples.append((path, idx))

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), 0)
        if self.transform:
            img = self.transform(img)
        return img, label

# ─── TRANSFORMS ───────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def set_trainable(model, n_unfreeze):
    for p in model.parameters():
        p.requires_grad = False
    for p in list(model.parameters())[-max(1, n_unfreeze):]:
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True

def train_epoch(model, loader, criterion, optimizer, scaler, use_amp, desc="Train"):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=desc, ncols=85, leave=False,
                bar_format="  {l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        if use_amp:
            with torch.amp.autocast("cuda"):
                out  = model(imgs)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
        pbar.set_postfix(loss=f"{loss_sum/total:.4f}", acc=f"{correct/total*100:.1f}%")
    return loss_sum / total, correct / total

def val_epoch(model, loader, criterion, use_amp, desc="Valid"):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=desc, ncols=85, leave=False,
                bar_format="  {l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
    with torch.no_grad():
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out  = model(imgs); loss = criterion(out, labels)
            else:
                out  = model(imgs); loss = criterion(out, labels)
            loss_sum += loss.item() * imgs.size(0)
            correct  += (out.argmax(1) == labels).sum().item()
            total    += imgs.size(0)
            pbar.set_postfix(loss=f"{loss_sum/total:.4f}", acc=f"{correct/total*100:.1f}%")
    return loss_sum / total, correct / total

def progress_bar(current, total, width=28):
    filled = int(width * current / total)
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] {current/total*100:.1f}% ({current}/{total})"

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Load config
    print("Loading class config...")
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    train_ds    = PlantDataset(config, "train", train_tf)
    val_ds      = PlantDataset(config, "valid", val_tf)
    NUM_CLASSES = len(train_ds.classes)

    print(f"  Classes    : {NUM_CLASSES}")
    print(f"  Train imgs : {len(train_ds):,}")
    print(f"  Valid imgs : {len(val_ds):,}")
    print(f"  Device     : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"  Batch size : {BATCH}")

    # Weighted sampler
    class_counts  = [0] * NUM_CLASSES
    for _, lbl in train_ds.samples:
        class_counts[lbl] += 1
    class_weights  = [1.0 / max(c, 1) for c in class_counts]
    sample_weights = [class_weights[lbl] for _, lbl in train_ds.samples]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_dl = DataLoader(train_ds, batch_size=BATCH, sampler=sampler,
                          num_workers=WORKERS, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                          num_workers=WORKERS, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2)

    # Model
    print("\nBuilding ResNet50 model...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, NUM_CLASSES))
    model = model.to(DEVICE)

    use_amp = torch.cuda.is_available()
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None
    print(f"  Mixed Precision (AMP) : {'ON' if use_amp else 'OFF'}")

    # Save class names
    with open(SAVE_DIR / "class_names.json", "w") as f:
        json.dump(train_ds.classes, f, indent=2)
    print(f"  Class names saved -> models/class_names.json")

    # Checkpoint resume
    CKPT_PATH       = SAVE_DIR / "checkpoint.pth"
    best_acc        = 0.0
    history         = []
    stage_results   = []
    start_stage_idx = 0
    start_ep        = 1
    global_ep       = 0

    if CKPT_PATH.exists():
        print(f"\nCheckpoint found! Resuming...")
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        best_acc        = ckpt["best_acc"]
        history         = ckpt.get("history", [])
        start_stage_idx = ckpt["stage_idx"]
        start_ep        = ckpt["epoch"] + 1
        global_ep       = ckpt["global_ep"]
        if start_ep > STAGES[start_stage_idx]["epochs"]:
            start_stage_idx += 1
            start_ep = 1
        print(f"  Resuming: Stage {start_stage_idx+1}, Ep {start_ep} | Best: {best_acc*100:.2f}%")
    else:
        print("Starting fresh training...")

    TOTAL_EPOCHS = sum(s["epochs"] for s in STAGES)
    train_start  = time.time()
    criterion    = nn.CrossEntropyLoss(label_smoothing=0.1)

    for stage_idx, stage in enumerate(STAGES):
        if stage_idx < start_stage_idx:
            global_ep += stage["epochs"]
            continue

        print(f"\n{'='*62}")
        print(f"  {stage['name']}  |  epochs={stage['epochs']}  lr={stage['lr']}")
        print(f"{'='*62}")

        set_trainable(model, stage["unfreeze"])
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params: {trainable:,}")

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=stage["lr"], weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=stage["epochs"], eta_min=stage["lr"] / 10
        )

        ep_range = range(start_ep if stage_idx == start_stage_idx else 1, stage["epochs"] + 1)
        stage_best = 0.0

        for ep in ep_range:
            global_ep += 1
            t0 = time.time()

            tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer,
                                          scaler, use_amp,
                                          desc=f"  Train {stage['name']} Ep{ep}/{stage['epochs']}")
            vl_loss, vl_acc = val_epoch(model, val_dl, criterion, use_amp,
                                        desc=f"  Valid {stage['name']} Ep{ep}/{stage['epochs']}")
            scheduler.step()

            elapsed       = time.time() - t0
            total_elapsed = time.time() - train_start
            avg_ep_time   = total_elapsed / global_ep
            eta_sec       = avg_ep_time * (TOTAL_EPOCHS - global_ep)
            eta_str       = f"{int(eta_sec//3600)}h {int((eta_sec%3600)//60)}m"

            if vl_acc > stage_best: stage_best = vl_acc
            marker = " ** BEST **" if vl_acc > best_acc else ""

            history.append({"stage": stage["name"], "epoch": ep,
                            "tr_loss": round(tr_loss,4), "tr_acc": round(tr_acc,4),
                            "vl_loss": round(vl_loss,4), "vl_acc": round(vl_acc,4)})

            print(f"\n  Overall  {progress_bar(global_ep, TOTAL_EPOCHS)}  ETA: {eta_str}")
            print(f"  Stage    {stage['name']}  Ep {ep}/{stage['epochs']}")
            print(f"  Train    loss={tr_loss:.4f}  acc={tr_acc*100:.2f}%")
            print(f"  Valid    loss={vl_loss:.4f}  acc={vl_acc*100:.2f}%  [{elapsed:.0f}s]{marker}")

            # Save best model
            if vl_acc > best_acc:
                best_acc = vl_acc
                torch.save({"model_state": model.state_dict(), "val_acc": vl_acc,
                            "num_classes": NUM_CLASSES, "epoch": ep, "stage": stage["name"]},
                           SAVE_DIR / "best_model.pth")
                print(f"  Saved best_model.pth  (val_acc={vl_acc*100:.2f}%)")

            # Save checkpoint every epoch
            torch.save({"model_state": model.state_dict(), "best_acc": best_acc,
                        "history": history, "stage_idx": stage_idx,
                        "epoch": ep, "global_ep": global_ep},
                       CKPT_PATH)

        stage_results.append({"stage": stage["name"], "best_val_acc": round(stage_best*100, 2)})
        start_ep = 1  # reset for next stage

    # Final summary
    total_time = time.time() - train_start
    with open(SAVE_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*62}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*62}")
    print(f"  Time             : {int(total_time//3600)}h {int((total_time%3600)//60)}m")
    print(f"  Best Val Acc     : {best_acc*100:.2f}%")
    print(f"  Total epochs     : {TOTAL_EPOCHS}")
    print(f"  Classes          : {NUM_CLASSES}")
    print(f"\n  Per-Stage:")
    for sr in stage_results:
        print(f"    {sr['stage']:<25} {sr['best_val_acc']}%")
    print(f"\n  Model  -> models/best_model.pth")
    print(f"  History-> models/history.json")
    print(f"{'='*62}")
    print("\n  Run: streamlit run 3_app.py\n")
