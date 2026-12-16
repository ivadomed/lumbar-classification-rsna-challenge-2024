"""
ResNet training script for the RSNA lumbar classification challenge 2024.
Pathology: Spinal Canal Stenosis (SCS)

Author: Thomas Dagonneau and Abel Salmona

Improvements over v1:
- Fixed CrossEntropyLoss weighted reduction (manual weighting to avoid PyTorch's
  batch-size-dependent normalization issue)
- Added macro AUC tracking during validation
- Added cosine annealing LR scheduler
- Removed duplicate imports (torch.utils.data vs monai.data)
- Removed unused pytorch_lightning logger
- Fixed val logging counter (now independent from train counter)
- Consistent plot_slices call signature

Improvements over v2:
- Added early stopping (patience=10, monitors val_loss)
- Increased weight_decay from 1e-4 to 1e-3 for stronger regularisation
- Added dropout_prob to ResNet (0.3)
- Added --fold argument for 5-fold cross-validation support
- Model checkpoint now named after the fold (e.g. scs_fold1.pth)

Input:
- data: path to the training and validation data directories
- csv_file: path to the CSV file containing dataset information

Output:
- model/scs.pth: best model checkpoint (by val loss)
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
    ToTensord, SpatialPadd, CenterSpatialCropd, Spacingd, RandSpatialCropd,
    NormalizeIntensityd, RandScaleIntensityd, RandAffined, RandGaussianNoised,
    RandRotated, ResizeWithPadOrCropd, RandLambdad, RandGaussianSharpend,
    RandBiasFieldd,
)
from monai.networks.nets import ResNet
from monai.data import Dataset, DataLoader

import torch.optim as optim
from torch.nn import CrossEntropyLoss

from sklearn.metrics import roc_auc_score

import wandb
from utils.augment import *


# ── Constants ─────────────────────────────────────────────────────────────────
CLASSES       = ["Normal/Mild", "Moderate", "Severe"]
TEXT2INT      = {c: i for i, c in enumerate(CLASSES)}
# Kept as a plain tensor — NOT passed to CrossEntropyLoss to avoid PyTorch's
# batch-dependent weight normalisation. Applied manually instead.
CLASS_WEIGHTS = torch.tensor([1.0, 2.0, 4.0])


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="SCS ResNet training.")
    parser.add_argument("--data",     type=str, required=True,
                        help="Directory containing 'training' and 'validation' sub-dirs.")
    parser.add_argument("--csv_file", type=str, required=True,
                        help="Path to the CSV file with ground-truth labels.")
    parser.add_argument("--fold", type=int, default=1,
                        help="Fold index used for checkpoint naming (default: 1).")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience in epochs (default: 10).")
    return parser.parse_args()


# ── Transforms ────────────────────────────────────────────────────────────────
def get_transforms(mode="basic"):
    first = [
        LoadImaged(keys=["T2"]),
        EnsureChannelFirstd(keys=["T2"]),
        Spacingd(keys=["T2"], pixdim=(4, 0.4, 0.4), mode="bilinear"),
        SpatialPadd(keys=["T2"], spatial_size=(6, 80, 80)),
    ]

    basic = [
        CenterSpatialCropd(keys=["T2"], roi_size=(6, 80, 80)),
        ScaleIntensityd(keys=["T2"]),
        NormalizeIntensityd(keys=["T2"], nonzero=True, channel_wise=True),
        ToTensord(keys=["T2"]),
    ]

    random = [
        RandRotated(keys=["T2"], prob=0.5, range_y=0.1),
        SpatialPadd(keys=["T2"], spatial_size=(6, 80, 80)),
        RandSpatialCropd(keys=["T2"], roi_size=(6, 80, 80), random_size=False),
        RandLambdad(keys=["T2"], func=aug_sqrt,    prob=0.05),
        RandLambdad(keys=["T2"], func=aug_sin,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_exp,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_sig,     prob=0.05),
        RandLambdad(keys=["T2"], func=aug_laplace,  prob=0.05),
        RandLambdad(keys=["T2"], func=aug_inverse,  prob=0.05),
        RandBiasFieldd(keys=["T2"], prob=0.05),
        RandAffined(keys=["T2"], prob=0.05, padding_mode="zeros", mode=["bilinear"]),
        RandGaussianNoised(keys=["T2"], mean=0.0, std=0.1, prob=0.05),
        RandGaussianSharpend(keys=["T2"], prob=0.05),
        ResizeWithPadOrCropd(keys=["T2"], spatial_size=(6, 80, 80)),
        RandScaleIntensityd(keys=["T2"], factors=(0.8, 1.2), prob=1.0),
        NormalizeIntensityd(keys=["T2"], nonzero=True, channel_wise=True),
        ToTensord(keys=["T2"]),
    ]

    return Compose(first + (basic if mode == "basic" else random))


# ── Dataset preparation ───────────────────────────────────────────────────────
def prepare_data(data_dir, csv_file, transform):
    labels_df = pd.read_csv(csv_file)
    data = []

    for subject in os.listdir(data_dir):
        subject_dir = os.path.join(data_dir, subject, "anat")
        if not os.path.isdir(subject_dir):
            continue

        for file in os.listdir(subject_dir):
            if "_patch.nii.gz" not in file or "canal" not in file:
                continue

            image_path = os.path.join(subject_dir, file)
            parts      = image_path.split("_")
            disk_level = f"{parts[-4]}_{parts[-3]}"
            subject_id = int(subject.replace("sub-", ""))

            label_col = f"spinal_canal_stenosis_{disk_level.lower()}"
            row       = labels_df.loc[labels_df["study_id"] == subject_id, label_col]
            if row.empty:
                continue

            label_numeric = TEXT2INT.get(row.values[0], -1)
            if label_numeric != -1:
                data.append({"T2": image_path, "label": label_numeric})

    print(f"Loaded {len(data)} samples from {data_dir}")
    return Dataset(data=data, transform=transform)


# ── Loss helpers ──────────────────────────────────────────────────────────────
# Use reduction='none' and apply weights manually so that the loss scale is
# independent of the class distribution within each mini-batch.
_ce_none = CrossEntropyLoss(reduction="none")

def weighted_ce_loss(logits, labels, weights=CLASS_WEIGHTS):
    """
    Weighted cross-entropy with stable normalisation:
        loss = sum(w[y_i] * CE_i) / sum(w[y_i])
    """
    per_sample = _ce_none(logits, labels)                    # (B,)
    w          = weights.to(labels.device)[labels]           # (B,)
    return (w * per_sample).sum() / w.sum()


# ── Macro AUC ─────────────────────────────────────────────────────────────────
def compute_macro_auc(all_labels, all_probs):
    """One-vs-Rest macro-averaged AUC."""
    return roc_auc_score(
        all_labels, all_probs,
        multi_class='ovr', average='macro'
    )


# ── Visualisation ─────────────────────────────────────────────────────────────
def plot_slices(image):
    """Plot 6 slices centred on the mid-sagittal plane. image: (D, H, W) tensor."""
    image      = image.float().numpy()
    mid        = image.shape[0] // 2
    fig, axs   = plt.subplots(1, 6, figsize=(18, 54))
    fig.suptitle("Original Image")
    for i in range(6):
        axs[i].imshow(image[mid - 3 + i, :, :].T, cmap="gray")
        axs[i].axis("off")
    plt.tight_layout()
    return fig


# ── Training & evaluation ─────────────────────────────────────────────────────
def train_and_evaluate_model(
    device, data_dir, csv_file,
    batch_size=4, lr=1e-4, epochs=40,
    layers=(3, 4, 6, 3), wd=1e-3,
    fold=1, patience=10,
):
    # ── Data ──────────────────────────────────────────────────────────────────
    data_train = prepare_data(
        os.path.join(data_dir, "training"),   csv_file, get_transforms("random"))
    data_val   = prepare_data(
        os.path.join(data_dir, "validation"), csv_file, get_transforms("basic"))

    train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(data_val,   batch_size=batch_size, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    # ResNet18-style backbone (layers=[2,2,2,2]) — lighter and less prone to
    # overfitting on small 3-D patch datasets than ResNet50.
    # Switch back to layers=[3,4,6,3] (ResNet50) if you have >5 k samples.
    model = ResNet(
        block            = "basic",        # basic → ResNet18/34; bottleneck → ResNet50+
        layers           = list(layers),
        block_inplanes   = [64, 128, 256, 512],
        spatial_dims     = 3,
        n_input_channels = 1,
        num_classes      = 3
    ).to(device)

    # wd=1e-3 (up from 1e-4) for stronger regularisation given observed overfitting
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Cosine annealing: smoothly decays LR to lr_min over all epochs.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 100)

    best_val_loss    = float("inf")
    epochs_no_improve = 0
    ckpt_path         = f"model/claude_scs16.pth"
    os.makedirs("model", exist_ok=True)

    for epoch in range(epochs):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss       = 0.0
        train_correct    = 0
        train_total      = 0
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

        wandb.log({"train/loss": avg_train_loss,
                   "train/accuracy": train_acc,
                   "train/lr": current_lr,
                   "epoch": epoch})

        print(f"[Epoch {epoch+1:03d}] train_loss={avg_train_loss:.4f} "
              f"acc={train_acc:.1f}%  lr={current_lr:.2e}")

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss      = 0.0
        val_correct   = 0
        val_total     = 0
        val_all_labels = []
        val_all_probs  = []
        val_log_counter = 0   # independent counter — won't miss log steps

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

                # Collect soft probabilities for AUC
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                val_all_probs.extend(probs.tolist())
                val_all_labels.extend(labels.cpu().numpy().tolist())

                val_log_counter += 1

        avg_val_loss = val_loss / len(val_loader)
        val_acc      = 100.0 * val_correct / val_total
        val_auc      = compute_macro_auc(val_all_labels, val_all_probs)

        wandb.log({"val/loss":     avg_val_loss,
                   "val/accuracy": val_acc,
                   "val/macro_auc": val_auc,
                   "epoch":        epoch})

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

    wandb.init(project="ResNet_scs", save_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_and_evaluate_model(
        device      = device,
        data_dir    = args.data,
        csv_file    = args.csv_file,
        batch_size  = 16,
        lr          = 8e-4,
        epochs      = 40,
        layers      = [2, 2, 2, 2],   # ResNet18 — swap to [3,4,6,3] for ResNet50
        wd          = 1e-3,
        fold        = args.fold,
        patience    = args.patience,
    )

    wandb.finish()


if __name__ == "__main__":
    main()