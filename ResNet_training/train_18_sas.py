"""
ResNet training script for the RSNA lumbar classification challenge 2024.
Pathology: Subarticular Stenosis (SAS) — left and right sides jointly.

Author: Thomas Dagonneau and Abel Salmona

Key differences from SCS/NFN:
- Image modality: T2, axial orientation (not sagittal)
- Patch size: 120×80×6 full axial patch, then cropped to 60×80×6 per side
- Left crop:  roi_center=(30,  40, 3) — left half of the axial slice
- Right crop: roi_center=(90,  40, 3) — right half of the axial slice
- Spacing: (0.4, 0.4, 4.4) — axial in-plane resolution
- Disk level parsed from parts[-3]_parts[-2]
- File filter: 'T2w', no 'sag' (axial patches only)
- Both sides loaded from the same image file; ConcatDataset merges them
- RandFlipd on axis=0 (left/right in axial plane)
- RandRotated uses range_z (axial rotation, not range_y)
- plot_slices slices along dim 2 (axial stack), not dim 0

Aligned with train_scs.py / train_nfn.py v3:
- Manual weighted CE loss (stable normalisation)
- Macro AUC tracked every validation epoch
- Cosine annealing LR scheduler
- Early stopping (--patience)
- Per-fold checkpoint naming (--fold)
- Independent val logging counter
- Removed duplicate imports, unused pytorch_lightning logger
- raise FileNotFoundError instead of print+return

Input:
- data:     directory containing 'training' and 'validation' sub-dirs
- csv_file: path to the CSV file with ground-truth labels

Output:
- model/sas_fold{N}.pth: best checkpoint by val loss
"""

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd,
    ToTensord, RandFlipd, SpatialPadd, CenterSpatialCropd, Spacingd,
    NormalizeIntensityd, RandScaleIntensityd, RandAffined, RandGaussianNoised,
    RandRotated, ResizeWithPadOrCropd, RandLambdad, RandGaussianSharpend,
    RandBiasFieldd, SpatialCropd, Flipd
)
from monai.networks.nets import ResNet
from monai.data import Dataset, DataLoader
from torch.utils.data import ConcatDataset

import torch.optim as optim
from torch.nn import CrossEntropyLoss

from sklearn.metrics import roc_auc_score

import wandb
from utils.augment import *


# ── Constants ─────────────────────────────────────────────────────────────────
CLASSES       = ["Normal/Mild", "Moderate", "Severe"]
TEXT2INT      = {c: i for i, c in enumerate(CLASSES)}
CLASS_WEIGHTS = torch.tensor([1.0, 2.0, 4.0])

FULL_PATCH  = (120, 80, 6)   # full axial patch after spacing/padding
SIDE_PATCH  = (60,  80, 6)   # per-side crop


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="SAS ResNet training.")
    parser.add_argument("--data",     type=str, required=True,
                        help="Directory containing 'training' and 'validation' sub-dirs.")
    parser.add_argument("--csv_file", type=str, required=True,
                        help="Path to the CSV file with ground-truth labels.")
    parser.add_argument("--fold",     type=int, default=1,
                        help="Fold index used for checkpoint naming (default: 1).")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience in epochs (default: 10).")
    return parser.parse_args()


# ── Transforms ────────────────────────────────────────────────────────────────
def get_transforms(mode="basic", left=True):
    # Axial orientation: spacing/padding/cropping operates on (H, W, D) = (120, 80, 6)
    first = [
        LoadImaged(keys=["T2"]),
        EnsureChannelFirstd(keys=["T2"]),
        Spacingd(keys=["T2"], pixdim=(0.4, 0.4, 4.4), mode="bilinear"),
        SpatialPadd(keys=["T2"], spatial_size=FULL_PATCH),
        CenterSpatialCropd(keys=["T2"], roi_size=FULL_PATCH),
    ]

    # Crop left or right half of the axial patch
    side_crop = [SpatialCropd(
        keys=["T2"],
        roi_size=SIDE_PATCH,
        roi_center=(30, 40, 3) if left else (90, 40, 3),
    )]

    flip = [
        Flipd(keys=["T2"], spatial_axis=0),  # left/right flip in axial plane
    ]

    basic = [
        ScaleIntensityd(keys=["T2"]),
        NormalizeIntensityd(keys=["T2"], nonzero=True, channel_wise=True),
        ToTensord(keys=["T2"]),
    ]

    random = [
        RandRotated(keys=["T2"], prob=0.5, range_z=0.1),    # in-plane rotation
        RandLambdad(keys=["T2"], func=aug_sqrt,    prob=0.05),
        RandLambdad(keys=["T2"], func=aug_sin,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_exp,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_sig,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_laplace, prob=0.05),
        RandLambdad(keys=["T2"], func=aug_inverse, prob=0.05),
        RandBiasFieldd(keys=["T2"], prob=0.05),
        RandAffined(keys=["T2"], prob=0.05, padding_mode="zeros", mode=["bilinear"]),
        RandGaussianNoised(keys=["T2"], mean=0.0, std=0.1, prob=0.05),
        RandGaussianSharpend(keys=["T2"], prob=0.05),
        ResizeWithPadOrCropd(keys=["T2"], spatial_size=SIDE_PATCH),
        RandScaleIntensityd(keys=["T2"], factors=(0.8, 1.2), prob=1.0),
        NormalizeIntensityd(keys=["T2"], nonzero=True, channel_wise=True),
        ToTensord(keys=["T2"]),
    ]

    return Compose(first + side_crop + (flip if left else []) + (basic if mode == "basic" else random))


# ── Dataset preparation ───────────────────────────────────────────────────────
def prepare_data(data_dir, csv_file, transform_left, transform_right):
    """Returns two Datasets (left, right) built from the same axial patch files."""
    labels_df   = pd.read_csv(csv_file)
    data_left   = []
    data_right  = []

    for subject in os.listdir(data_dir):
        subject_dir = os.path.join(data_dir, subject, "anat")
        if not os.path.isdir(subject_dir):
            continue

        for file in os.listdir(subject_dir):
            if "_patch.nii.gz" not in file or "sag" in file or "T2w" not in file:
                continue

            t2_path    = os.path.join(subject_dir, file)
            parts      = t2_path.split("_")
            disk_level = f"{parts[-3]}_{parts[-2]}"
            subject_id = int(subject.replace("sub-", ""))

            for side in ("left", "right"):
                label_col = f"{side}_subarticular_stenosis_{disk_level.lower()}"
                row = labels_df.loc[labels_df["study_id"] == subject_id, label_col]
                if row.empty:
                    continue
                label_numeric = TEXT2INT.get(row.values[0], -1)
                if label_numeric == -1:
                    continue
                entry = {"T2": t2_path, "label": label_numeric}
                if side == "right":
                    data_right.append(entry)
                else:
                    data_left.append(entry)

    print(f"Loaded {len(data_left)} left + {len(data_right)} right samples from {data_dir}")
    return (
        Dataset(data=data_left,  transform=transform_left),
        Dataset(data=data_right, transform=transform_right),
    )


# ── Loss ──────────────────────────────────────────────────────────────────────
_ce_none = CrossEntropyLoss(reduction="none")

def weighted_ce_loss(logits, labels, weights=CLASS_WEIGHTS):
    """Weighted CE: sum(w[y_i] * CE_i) / sum(w[y_i])"""
    per_sample = _ce_none(logits, labels)
    w          = weights.to(labels.device)[labels]
    return (w * per_sample).sum() / w.sum()


# ── Macro AUC ─────────────────────────────────────────────────────────────────
def compute_macro_auc(all_labels, all_probs):
    """One-vs-Rest macro-averaged AUC."""
    return roc_auc_score(
        all_labels, all_probs,
        multi_class="ovr", average="macro",
    )


# ── Visualisation ─────────────────────────────────────────────────────────────
def plot_slices(image):
    """Plot 6 axial slices. SAS patches are (H, W, D) so we slice along dim 2."""
    image    = image.float().numpy()
    mid      = image.shape[2] // 2
    fig, axs = plt.subplots(1, 6, figsize=(18, 54))
    fig.suptitle("Original Image")
    for i in range(6):
        axs[i].imshow(image[:, :, mid - 3 + i].T, cmap="gray")
        axs[i].axis("off")
    plt.tight_layout()
    return fig


# ── Training & evaluation ─────────────────────────────────────────────────────
def train_and_evaluate_model(
    device, data_dir, csv_file,
    batch_size=16, lr=8e-4, epochs=40,
    layers=(2, 2, 2, 2), wd=1e-3,
    fold=1, patience=10,
):
    # ── Data ──────────────────────────────────────────────────────────────────
    train_left, train_right = prepare_data(
        os.path.join(data_dir, "training"), csv_file,
        get_transforms("random", left=True),
        get_transforms("random", left=False),
    )
    val_left, val_right = prepare_data(
        os.path.join(data_dir, "validation"), csv_file,
        get_transforms("basic", left=True),
        get_transforms("basic", left=False),
    )

    train_loader = DataLoader(
        ConcatDataset([train_left, train_right]),
        batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        ConcatDataset([val_left, val_right]),
        batch_size=batch_size, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    # ResNet18 default; SAS has ~2× more samples than SCS (both sides) so
    # ResNet50 (layers=[3,4,6,3]) is worth trying if you see underfitting.
    model = ResNet(
        block            = "basic",
        layers           = list(layers),
        block_inplanes   = [64, 128, 256, 512],
        spatial_dims     = 3,
        n_input_channels = 1,
        num_classes      = 3,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 100)

    best_val_loss     = float("inf")
    epochs_no_improve = 0
    ckpt_path         = f"model/sas_fold{fold}.pth"
    os.makedirs("model", exist_ok=True)

    for epoch in range(epochs):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss        = 0.0
        train_correct     = 0
        train_total       = 0
        train_log_counter = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [train]"):
            inputs = batch["T2"].to(device)
            labels = batch["label"].to(device)

            if train_log_counter % 500 == 0:
                fig = plot_slices(inputs[0].detach().cpu().squeeze())
                wandb.log({"training_images": wandb.Image(fig)})
                plt.close(fig)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss    = weighted_ce_loss(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            preds          = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += labels.size(0)
            train_log_counter += 1

        scheduler.step()

        avg_train_loss = train_loss / len(train_loader)
        train_acc      = 100.0 * train_correct / train_total
        current_lr     = scheduler.get_last_lr()[0]

        wandb.log({"train/loss":     avg_train_loss,
                   "train/accuracy": train_acc,
                   "train/lr":       current_lr,
                   "epoch":          epoch})

        print(f"[Epoch {epoch+1:03d}] train_loss={avg_train_loss:.4f} "
              f"acc={train_acc:.1f}%  lr={current_lr:.2e}")

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss        = 0.0
        val_correct     = 0
        val_total       = 0
        val_all_labels  = []
        val_all_probs   = []
        val_log_counter = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [val]"):
                inputs = batch["T2"].to(device)
                labels = batch["label"].to(device)

                if val_log_counter % 500 == 0:
                    fig = plot_slices(inputs[0].detach().cpu().squeeze())
                    wandb.log({"val_images": wandb.Image(fig)})
                    plt.close(fig)

                outputs = model(inputs)
                loss    = weighted_ce_loss(outputs, labels)

                val_loss    += loss.item()
                preds        = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                val_all_probs.extend(probs.tolist())
                val_all_labels.extend(labels.cpu().numpy().tolist())

                val_log_counter += 1

        avg_val_loss = val_loss / len(val_loader)
        val_acc      = 100.0 * val_correct / val_total
        val_auc      = compute_macro_auc(val_all_labels, val_all_probs)

        wandb.log({"val/loss":      avg_val_loss,
                   "val/accuracy":  val_acc,
                   "val/macro_auc": val_auc,
                   "epoch":         epoch})

        print(f"           val_loss={avg_val_loss:.4f}  "
              f"acc={val_acc:.1f}%  macroAUC={val_auc:.4f}")

        # ── Checkpoint & early stopping ───────────────────────────────────────
        if avg_val_loss < best_val_loss:
            print(f"  ✓ val_loss improved {best_val_loss:.4f} → {avg_val_loss:.4f}. Saving.")
            best_val_loss     = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
            print(f"  · No improvement for {epochs_no_improve}/{patience} epochs.")
            if epochs_no_improve >= patience:
                print(f"  ✗ Early stopping triggered at epoch {epoch+1}.")
                break

    print(f"Training finished. Best val_loss={best_val_loss:.4f} → {ckpt_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data directory not found: {args.data}")
    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(f"CSV file not found: {args.csv_file}")

    wandb.init(project="ResNet_sas", save_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_and_evaluate_model(
        device     = device,
        data_dir   = args.data,
        csv_file   = args.csv_file,
        batch_size = 16,
        lr         = 8e-4,
        epochs     = 40,
        layers     = [2, 2, 2, 2],   # ResNet18 — swap to [3,4,6,3] for ResNet50
        wd         = 1e-3,
        fold       = args.fold,
        patience   = args.patience,
    )

    wandb.finish()


if __name__ == "__main__":
    main()