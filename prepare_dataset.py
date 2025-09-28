# prepare_dataset.py
import os
import shutil
import random
import math

# --- CONFIGURATION ---
# Paths to your source folders (from Step 1)
SOURCE_CANCER_DIR = '_source_cancer'
SOURCE_NON_CANCER_DIR = '_source_non_cancer'

# Path to the destination folder for the final dataset
BASE_DEST_DIR = 'data'

# Proportions for the split (e.g., 70% train, 15% validation, 15% test)
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
# --- END CONFIGURATION ---

def split_files(source_dir, dest_base_path, class_name):
    """
    Splits files from a source directory into train, validation, and test sets.
    """
    # Create destination directories if they don't exist
    train_dir = os.path.join(dest_base_path, 'train', class_name)
    val_dir = os.path.join(dest_base_path, 'val', class_name)
    test_dir = os.path.join(dest_base_path, 'test', class_name)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Get list of files and shuffle them
    files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    random.shuffle(files)

    # Calculate split indices
    total_files = len(files)
    train_split_index = math.floor(total_files * TRAIN_RATIO)
    validation_split_index = math.floor(total_files * (TRAIN_RATIO + VALIDATION_RATIO))

    # Get the file lists for each set
    train_files = files[:train_split_index]
    validation_files = files[train_split_index:validation_split_index]
    test_files = files[validation_split_index:]

    # Function to copy files
    def copy_files(file_list, dest_folder):
        for file_name in file_list:
            source_path = os.path.join(source_dir, file_name)
            dest_path = os.path.join(dest_folder, file_name)
            shutil.copyfile(source_path, dest_path)

    # Copy files to their respective directories
    copy_files(train_files, train_dir)
    copy_files(validation_files, val_dir)
    copy_files(test_files, test_dir)

    print(f"Processed '{class_name}': {len(train_files)} train, {len(validation_files)} val, {len(test_files)} test")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Clean up existing data directory if it exists
    if os.path.exists(BASE_DEST_DIR):
        print(f"Removing existing directory: {BASE_DEST_DIR}")
        shutil.rmtree(BASE_DEST_DIR)

    print("Splitting 'cancer' images...")
    split_files(SOURCE_CANCER_DIR, BASE_DEST_DIR, 'cancer')

    print("Splitting 'non_cancer' images...")
    split_files(SOURCE_NON_CANCER_DIR, BASE_DEST_DIR, 'non_cancer')

    print("\nDataset preparation complete!")
    print(f"Your organized dataset is now ready in the '{BASE_DEST_DIR}' folder.")