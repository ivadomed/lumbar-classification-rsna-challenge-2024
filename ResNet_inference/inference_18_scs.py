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


def parse_args():
    parser = argparse.ArgumentParser(description="SCS inference script.")
    parser.add_argument('--data',       required=True,  help="Path to the data directory.")
    parser.add_argument('--model_path', required=True,  help="Path to the folder containing scs.pth.")
    parser.add_argument('--output_csv', required=True,  help="Path for the output CSV.")
    return parser.parse_args()


def get_transforms():
    return Compose([
        LoadImaged(keys=['T2']),
        EnsureChannelFirstd(keys=['T2']),
        Spacingd(keys=['T2'], pixdim=(4, 0.4, 0.4), mode='bilinear'),
        SpatialPadd(keys=['T2'], spatial_size=(6, 80, 80)),
        CenterSpatialCropd(keys=['T2'], roi_size=(6, 80, 80)),
        ScaleIntensityd(keys=['T2']),
        NormalizeIntensityd(keys=['T2'], nonzero=True, channel_wise=True),
        ToTensord(keys=['T2']),
    ])


def prepare_data(data_dir, transform):
    data = []
    for subject in os.listdir(data_dir):
        subject_dir = os.path.join(data_dir, subject, 'anat')
        if not os.path.isdir(subject_dir):
            continue
        for file in os.listdir(subject_dir):
            if '_patch.nii.gz' not in file or 'canal' not in file:
                continue
            image_path = os.path.join(subject_dir, file)
            parts      = image_path.split('_')
            disk_level = f"{parts[-4]}_{parts[-3]}"
            subject_id = subject.replace('sub-', '')
            # label key encodes subject + pathology + level for later CSV writing
            label_key  = f"{subject}_spinal_canal_stenosis_{disk_level.lower()}"
            data.append({"T2": image_path, "label": label_key})

    print(f"Loaded {len(data)} samples from {data_dir}")
    return Dataset(data=data, transform=transform)


def load_model(model_path, filename, device, layers=(2, 2, 2, 2)):
    """Load a single ResNet checkpoint. layers=(2,2,2,2) matches the ResNet18
    trained in train_scs.py — change to (3,4,6,3) if you used ResNet50."""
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


def inference(device, data_dir, model_path, batch_size=2, layers=(2, 2, 2, 2)):
    dataset     = prepare_data(data_dir, get_transforms())
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # ── Load model(s) ─────────────────────────────────────────────────────────
    # To ensemble, load additional checkpoints and average logits below.
    models = [
        load_model(model_path, 'claude_scs16.pth', device, layers),
        # load_model(model_path, 'scs_2.pth', device, layers),
        # load_model(model_path, 'scs_3.pth', device, layers),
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


def write_csv(predictions, output_csv):
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "pathology", "level",
                         "Normal/Mild", "Moderate", "Severe"])
        for label_key, probs in predictions:
            # label_key format: sub-XXXXX_spinal_canal_stenosis_lX_lX
            parts     = label_key.split("_")
            subject   = parts[0]                    # sub-XXXXX
            pathology = "_".join(parts[1:-2])       # spinal_canal_stenosis
            level     = "_".join(parts[-2:])        # lX_lX
            writer.writerow([
                subject, pathology, level,
                round(probs[0], 2), round(probs[1], 2), round(probs[2], 2),
            ])
    print(f"Saved predictions → {output_csv}")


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
        batch_size = 16,
        layers     = (2, 2, 2, 2),   # ResNet18 — swap to (3,4,6,3) for ResNet50
    )

    write_csv(predictions, args.output_csv)


if __name__ == "__main__":
    main()
    