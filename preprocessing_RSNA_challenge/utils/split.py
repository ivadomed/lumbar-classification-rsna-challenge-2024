import os
import shutil
import random

def create_dir(path):
    os.makedirs(path, exist_ok=True)

def split_dataset_with_fixed_val_ratio(input_dir, output_dir, test_ratio=0.10, val_ratio=0.20, k=1, seed=42):
    """
    Splits a dataset into a test set and k training/validation folds, where each fold uses
    a fixed validation ratio of 20%.

    Parameters:
    - input_dir (str): Path to input dataset folder containing subdirectories.
    - output_dir (str): Path to output folder for test and fold subfolders.
    - test_ratio (float): Fraction of data to reserve as test set.
    - val_ratio (float): Fraction of data (after test split) to use as validation per fold.
    - k (int): Number of cross-validation folds.
    - seed (int): Random seed for reproducibility.
    """
    subdirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    random.seed(seed)
    random.shuffle(subdirs)

    # Split off the test set
    test_size = int(len(subdirs) * test_ratio)
    test_subdirs = subdirs[:test_size]
    remaining_subdirs = subdirs[test_size:]

    test_dir = os.path.join(output_dir, 'test')
    create_dir(test_dir)
    for subdir in test_subdirs:
        shutil.copytree(os.path.join(input_dir, subdir), os.path.join(test_dir, subdir))

    print(f"Test set: {len(test_subdirs)} samples")

    # Compute fixed validation size (20% of remaining)
    val_size = int(len(remaining_subdirs) * val_ratio)

    for i in range(k):
        random.seed(seed + i)  # different split per fold
        shuffled = remaining_subdirs.copy()
        random.shuffle(shuffled)
        val_subdirs = shuffled[:val_size]
        train_subdirs = shuffled[val_size:]

        fold_name = f"fold{i+1}"
        train_dir = os.path.join(output_dir, fold_name, "training")
        val_dir = os.path.join(output_dir, fold_name, "validation")
        create_dir(train_dir)
        create_dir(val_dir)

        for subdir in val_subdirs:
            shutil.copytree(os.path.join(input_dir, subdir), os.path.join(val_dir, subdir))
        for subdir in train_subdirs:
            shutil.copytree(os.path.join(input_dir, subdir), os.path.join(train_dir, subdir))

        print(f"{fold_name}: Training={len(train_subdirs)}, Validation={len(val_subdirs)}")

# Example usage
input_directory = "rsna_challenge_data"
output_directory = "rsna_challenge_split"
split_dataset_with_fixed_val_ratio(input_directory, output_directory)
