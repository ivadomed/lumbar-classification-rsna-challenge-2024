"""
Inference script for Neural Foraminal Narrowing (NFN).
Mirrors inference_scs.py — adapted for NFN-specific details:

  - Modality   : T1, sagittal
  - File filter: 'foramen' + 'T1w' + '_patch.nii.gz'
  - Disk level : parts[-5]_parts[-4]
  - Side       : 'left' / 'right' in filename
  - Spacing    : (4, 0.4, 0.4)
  - Patch      : (6, 100, 100)
  - label key  : sub-XXXXX_{left|right}_neural_foraminal_narrowing_lX_lX

Usage:
    python inference_nfn.py \\
        --data     /path/to/nii_data \\
        --model_path /path/to/model/folder \\
        --output_csv predictions_nfn.csv

The model folder must contain at least 'nfn_fold1.pth'.
Uncomment additional checkpoints in load_models() to run a fold ensemble.
"""

import os
import csv
import argparse
import torch
from tqdm import tqdm
from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd,
    ToTensord, SpatialPadd, CenterSpatialCropd, Spacingd,
    NormalizeIntensityd,
)
from monai.networks.nets import ResNet


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="NFN inference script.")
    parser.add_argument('--data',        required=True, help="Path to the data directory.")
    parser.add_argument('--model_path',  required=True, help="Path to the folder containing nfn_fold*.pth.")
    parser.add_argument('--output_csv',  required=True, help="Path for the output CSV.")
    return parser.parse_args()


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms():
    """
    Matches train_nfn.py basic (val-time) transforms exactly:
      - T1 sagittal, spacing (4, 0.4, 0.4)
      - Pad/crop to (6, 100, 100)
      - ScaleIntensity → NormalizeIntensity (nonzero, channel-wise)
    """
    return Compose([
        LoadImaged(keys=['T1']),
        EnsureChannelFirstd(keys=['T1']),
        Spacingd(keys=['T1'], pixdim=(4, 0.4, 0.4), mode='bilinear'),
        SpatialPadd(keys=['T1'], spatial_size=(6, 100, 100)),
        CenterSpatialCropd(keys=['T1'], roi_size=(6, 100, 100)),
        ScaleIntensityd(keys=['T1']),
        NormalizeIntensityd(keys=['T1'], nonzero=True, channel_wise=True),
        ToTensord(keys=['T1']),
    ])


# ── Dataset preparation ───────────────────────────────────────────────────────

def prepare_data(data_dir, transform):
    """
    Scans data_dir for NFN patches and returns a MONAI Dataset.

    File filter  : 'foramen' + 'T1w' + '_patch.nii.gz' in filename
    Disk level   : parts[-5]_parts[-4]   (e.g. L4_L5)
    Side         : 'left' / 'right' embedded in filename
    label key    : sub-XXXXX_{side}_neural_foraminal_narrowing_{level}
                   — used verbatim as row_id for CSV writing
    """
    data = []
    for subject in os.listdir(data_dir):
        subject_dir = os.path.join(data_dir, subject, 'anat')
        if not os.path.isdir(subject_dir):
            continue
        for file in os.listdir(subject_dir):
            if '_patch.nii.gz' not in file or 'foramen' not in file or 'T1w' not in file:
                continue

            t1_path    = os.path.join(subject_dir, file)
            parts      = t1_path.split('_')
            disk_level = f"{parts[-5]}_{parts[-4]}"

            if 'left' in file:
                side = 'left'
            elif 'right' in file:
                side = 'right'
            else:
                continue  # skip if side is ambiguous

            label_key = f"{subject}_{side}_neural_foraminal_narrowing_{disk_level.lower()}"
            data.append({"T1": t1_path, "label": label_key})

    print(f"Loaded {len(data)} samples from {data_dir}")
    return Dataset(data=data, transform=transform)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path, filename, device, layers=(2, 2, 2, 2)):
    """
    Load a single ResNet checkpoint.
    layers=(2,2,2,2) → ResNet18, matching train_nfn.py.
    Swap to (3,4,6,3) if you trained with ResNet50.
    """
    model = ResNet(
        block            = 'basic',          # 'bottleneck' for ResNet50
        layers           = list(layers),
        block_inplanes   = [64, 128, 256, 512],
        spatial_dims     = 3,
        n_input_channels = 1,
        num_classes      = 3,
    ).to(device)
    ckpt = os.path.join(model_path, filename)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded {ckpt}")
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def inference(device, data_dir, model_path, batch_size=32, layers=(2, 2, 2, 2)):
    dataset     = prepare_data(data_dir, get_transforms())
    data_loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = 4,
        pin_memory  = True,
    )

    # ── Load model(s) ─────────────────────────────────────────────────────────
    # Uncomment additional folds to run a fold ensemble (logits are averaged).
    models = [
        load_model(model_path, 'nfn_fold1.pth', device, layers),
        # load_model(model_path, 'nfn_fold2.pth', device, layers),
        # load_model(model_path, 'nfn_fold3.pth', device, layers),
        # load_model(model_path, 'nfn_fold4.pth', device, layers),
        # load_model(model_path, 'nfn_fold5.pth', device, layers),
    ]

    predictions = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inference"):
            inputs = batch["T1"].to(device)
            labels = batch["label"]

            # Average logits across ensemble, then softmax once
            logits = sum(m(inputs) for m in models) / len(models)
            probs  = logits.softmax(dim=1).cpu().numpy()

            for label, prob in zip(labels, probs):
                predictions.append((label, prob.tolist()))

    return sorted(predictions, key=lambda x: x[0])


# ── CSV output ────────────────────────────────────────────────────────────────

def write_csv(predictions, output_csv):
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "side", "pathology", "level",
                         "Normal/Mild", "Moderate", "Severe"])
        for label_key, probs in predictions:
            # label_key: sub-XXXXX_{left|right}_neural_foraminal_narrowing_lX_lX
            parts     = label_key.split("_")
            subject   = parts[0]                    # sub-XXXXX
            side      = parts[1]                    # left / right
            pathology = "_".join(parts[2:-2])       # neural_foraminal_narrowing
            level     = "_".join(parts[-2:])        # lX_lX
            writer.writerow([
                subject, side, pathology, level,
                round(probs[0], 4), round(probs[1], 4), round(probs[2], 4),
            ])
    print(f"Saved predictions → {output_csv}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model folder not found: {args.model_path}")
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data directory not found: {args.data}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    predictions = inference(
        device     = device,
        data_dir   = args.data,
        model_path = args.model_path,
        batch_size = 32,             # tune to your GPU memory
        layers     = (2, 2, 2, 2),  # ResNet18 — swap to (3,4,6,3) for ResNet50
    )

    write_csv(predictions, args.output_csv)


if __name__ == "__main__":
    main()