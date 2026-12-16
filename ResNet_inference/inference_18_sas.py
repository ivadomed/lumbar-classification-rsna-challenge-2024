"""
Inference script for Subarticular Stenosis (SAS).
Mirrors inference_nfn.py — adapted for SAS-specific details:

  - Modality   : T2, axial orientation
  - File filter: no 'sag' + 'T2w' + '_patch.nii.gz'
  - Disk level : parts[-3]_parts[-2]
  - Side       : derived from ConcatDataset (both sides from same file)
  - Spacing    : (0.4, 0.4, 4.4)
  - Full patch : (120, 80, 6)  → cropped to (60, 80, 6) per side
  - Left crop  : roi_center=(30, 40, 3)
  - Right crop : roi_center=(90, 40, 3)
  - label key  : sub-XXXXX_{left|right}_subarticular_stenosis_lX_lX

Usage:
    python inference_sas.py \\
        --data     /path/to/nii_data \\
        --model_path /path/to/model/folder \\
        --output_csv predictions_sas.csv

The model folder must contain at least 'sas_fold1.pth'.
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
    NormalizeIntensityd, SpatialCropd, Flipd
)
from monai.networks.nets import ResNet
from torch.utils.data import ConcatDataset


# ── Constants ─────────────────────────────────────────────────────────────────

FULL_PATCH = (120, 80, 6)   # full axial patch after spacing/padding
SIDE_PATCH = (60,  80, 6)   # per-side crop


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="SAS inference script.")
    parser.add_argument('--data',        required=True, help="Path to the data directory.")
    parser.add_argument('--model_path',  required=True, help="Path to the folder containing sas_fold*.pth.")
    parser.add_argument('--output_csv',  required=True, help="Path for the output CSV.")
    return parser.parse_args()


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(left=True):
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

    

    return Compose(first + side_crop + (flip if left else []) + basic )


# ── Dataset preparation ───────────────────────────────────────────────────────

def prepare_data(data_dir, transform_left, transform_right):
    """
    Scans data_dir for SAS axial patches and returns a ConcatDataset
    merging left and right datasets (same file, different crops).

    File filter  : 'T2w' + '_patch.nii.gz' in filename, 'sag' NOT in filename
    Disk level   : parts[-3]_parts[-2]   (e.g. L4_L5)
    label key    : sub-XXXXX_{left|right}_subarticular_stenosis_{level}
                   — used verbatim as row_id for CSV writing
    """
    data_left  = []
    data_right = []

    for subject in os.listdir(data_dir):
        subject_dir = os.path.join(data_dir, subject, 'anat')
        if not os.path.isdir(subject_dir):
            continue
        for file in os.listdir(subject_dir):
            if '_patch.nii.gz' not in file or 'sag' in file or 'T2w' not in file:
                continue

            t2_path    = os.path.join(subject_dir, file)
            parts      = t2_path.split('_')
            disk_level = f"{parts[-3]}_{parts[-2]}"

            for side, data_list in (('left', data_left), ('right', data_right)):
                label_key = (
                    f"{subject}_{side}_subarticular_stenosis"
                    f"_{disk_level.lower()}"
                )
                data_list.append({"T2": t2_path, "label": label_key})

    print(
        f"Loaded {len(data_left)} left + {len(data_right)} right samples "
        f"from {data_dir}"
    )

    dataset_left  = Dataset(data=data_left,  transform=transform_left)
    dataset_right = Dataset(data=data_right, transform=transform_right)
    return ConcatDataset([dataset_left, dataset_right])


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path, filename, device, layers=(2, 2, 2, 2)):
    """
    Load a single ResNet checkpoint.
    layers=(2,2,2,2) → ResNet18, matching train_sas.py.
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
    dataset = prepare_data(
        data_dir,
        transform_left  = get_transforms(left=True),
        transform_right = get_transforms(left=False),
    )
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
        load_model(model_path, 'sas_fold1.pth', device, layers),
        # load_model(model_path, 'sas_fold2.pth', device, layers),
        # load_model(model_path, 'sas_fold3.pth', device, layers),
        # load_model(model_path, 'sas_fold4.pth', device, layers),
        # load_model(model_path, 'sas_fold5.pth', device, layers),
    ]

    predictions = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inference"):
            inputs = batch["T2"].to(device)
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
            # label_key: sub-XXXXX_{left|right}_subarticular_stenosis_lX_lX
            parts     = label_key.split("_")
            subject   = parts[0]                    # sub-XXXXX
            side      = parts[1]                    # left / right
            pathology = "_".join(parts[2:-2])       # subarticular_stenosis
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