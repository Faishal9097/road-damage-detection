"""
Dataset Manager - Handles existing dataset without downloading
"""

import os
import sys
import shutil
import json
from pathlib import Path
from tqdm import tqdm
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from config import (
    DATASET_SOURCE_PATH, DATA_DIR,
    DATASET_STRUCTURE, CLASS_NAMES
)
from utils import setup_logger

logger = setup_logger(__name__)

class DatasetManager:
    """
    Manages existing dataset without downloading
    Assumes dataset is already downloaded and available locally
    """

    def __init__(self, source_path=None, target_path=None):
        """
        Args:
            source_path: Path to source dataset (if None, uses config)
            target_path: Path to working directory (if None, uses config)
        """
        self.source_path = Path(source_path) if source_path else DATASET_SOURCE_PATH
        self.target_path = Path(target_path) if target_path else DATA_DIR

        logger.info(f"Source dataset: {self.source_path}")
        logger.info(f"Working directory: {self.target_path}")

    def verify_source_structure(self):
        """Verify the source dataset has correct structure"""
        print("\n🔍 Verifying source dataset structure...")

        if not self.source_path.exists():
            print(f"❌ Source path does not exist: {self.source_path}")
            return False

        # Check for expected structure
        required_splits = ['train', 'val', 'test']  # <-- ADDED 'val'
        found_splits = []

        for split in required_splits:
            split_path = self.source_path / split
            if split_path.exists():
                found_splits.append(split)

                # Check for images folder
                images_path = split_path / "images"
                if not images_path.exists():
                    print(f"❌ Missing 'images' folder in {split}")
                    return False

                # Check for labels folder (only for train/val)
                if split in ['train', 'val']:
                    labels_path = split_path / "labels"
                    if not labels_path.exists():
                        print(f"⚠️  Missing 'labels' folder in {split} (but will continue)")

        if not found_splits:
            print("❌ No valid dataset splits found")
            return False

        print(f"✅ Found dataset splits: {found_splits}")

        # Count files
        for split in found_splits:
            split_path = self.source_path / split
            images_path = split_path / "images"
            labels_path = split_path / "labels" if (split_path / "labels").exists() else None

            # Count images
            images = list(images_path.glob("*"))
            print(f"\n{split.upper()}:")
            print(f"  Images: {len(images)}")

            # Count labels
            if labels_path and labels_path.exists():
                labels = list(labels_path.glob("*.txt"))
                print(f"  Labels: {len(labels)}")

                # Check correspondence
                if images:
                    image_names = {f.stem for f in images}
                    label_names = {f.stem for f in labels}

                    missing_labels = image_names - label_names
                    extra_labels = label_names - image_names

                    if missing_labels:
                        print(f"  ⚠️  Missing labels: {len(missing_labels)} images")
                    if extra_labels:
                        print(f"  ⚠️  Extra labels: {len(extra_labels)} files")

        return True

    def setup_working_dataset(self):
        """Copy dataset to working directory with proper structure"""
        print("\n📁 Setting up working dataset...")

        if not self.verify_source_structure():
            return False

        total_copied = 0

        # Process each split
        for split in ['train', 'val', 'test']:
            source_split = self.source_path / split

            if not source_split.exists():
                print(f"⚠️  {split} split not found in source, skipping...")
                continue

            print(f"\nProcessing {split} set...")

            # Copy images
            source_images = source_split / "images"
            target_images = self.target_path / split / "images"

            if source_images.exists():
                image_files = list(source_images.glob("*"))
                for img_file in tqdm(image_files, desc=f"Copying {split} images"):
                    if img_file.is_file():
                        shutil.copy2(img_file, target_images / img_file.name)
                        total_copied += 1
            else:
                print(f"⚠️  No images found for {split}")

            # Copy labels (except for test)
            if split != 'test':
                source_labels = source_split / "labels"
                target_labels = self.target_path / split / "labels"

                if source_labels and source_labels.exists():
                    label_files = list(source_labels.glob("*.txt"))
                    for label_file in tqdm(label_files, desc=f"Copying {split} labels"):
                        if label_file.is_file():
                            shutil.copy2(label_file, target_labels / label_file.name)
                            total_copied += 1

        print(f"\n✅ Copied {total_copied} files to working directory")
        return True

    def create_yolo_config(self):
        """Create YOLO dataset configuration file"""
        config_content = f"""# Road Damage Dataset Configuration
path: {self.target_path.absolute()}
train: train/images
val: val/images
test: test/images

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""

        config_path = self.target_path / "dataset.yaml"
        with open(config_path, 'w') as f:
            f.write(config_content)

        print(f"📄 Created YOLO config: {config_path}")
        return config_path

    def verify_working_dataset(self):
        """Verify the working dataset"""
        print("\n🔍 Verifying working dataset...")

        stats = {}

        for split in ['train', 'val', 'test']:
            images_dir = self.target_path / split / "images"
            labels_dir = self.target_path / split / "labels" if split != 'test' else None

            images = list(images_dir.glob("*"))
            labels = list(labels_dir.glob("*.txt")) if labels_dir and labels_dir.exists() else []

            stats[split] = {
                'images': len(images),
                'labels': len(labels)
            }

            print(f"\n{split.upper()}:")
            print(f"  Images: {stats[split]['images']}")
            if split != 'test':
                print(f"  Labels: {stats[split]['labels']}")

                # Check correspondence
                if images:
                    image_names = {f.stem for f in images}
                    label_names = {f.stem for f in labels}

                    missing_labels = image_names - label_names
                    extra_labels = label_names - image_names

                    if missing_labels:
                        print(f"  ⚠️  Missing labels: {len(missing_labels)} images")
                    if extra_labels:
                        print(f"  ⚠️  Extra labels: {len(extra_labels)} files")

        total_images = sum(stats[s]['images'] for s in stats)
        print(f"\n📊 Total images in working directory: {total_images}")

        # Save statistics
        stats_path = self.target_path.parent / "reports" / "dataset_stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)

        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"📊 Statistics saved to: {stats_path}")

        return stats

    def create_symlinks(self):
        """Create symbolic links instead of copying (saves disk space)"""
        if os.name == 'nt':  # Windows
            print("⚠️  Symbolic links on Windows require admin privileges")
            return False

        print("\n🔗 Creating symbolic links (saves disk space)...")

        total_links = 0

        for split in ['train', 'val', 'test']:
            source_split = self.source_path / split

            if not source_split.exists():
                continue

            # Create images symlinks
            source_images = source_split / "images"
            target_images = self.target_path / split / "images"

            if source_images.exists():
                target_images.mkdir(parents=True, exist_ok=True)
                for img_file in source_images.glob("*"):
                    if img_file.is_file():
                        target_file = target_images / img_file.name
                        if not target_file.exists():
                            os.symlink(img_file.absolute(), target_file)
                            total_links += 1

            # Create labels symlinks (except for test)
            if split != 'test':
                source_labels = source_split / "labels"
                target_labels = self.target_path / split / "labels"

                if source_labels and source_labels.exists():
                    target_labels.mkdir(parents=True, exist_ok=True)
                    for label_file in source_labels.glob("*.txt"):
                        if label_file.is_file():
                            target_file = target_labels / label_file.name
                            if not target_file.exists():
                                os.symlink(label_file.absolute(), target_file)
                                total_links += 1

        print(f"✅ Created {total_links} symbolic links")
        return True

    def setup_dataset(self, use_symlinks=False):
        """Main function to setup dataset"""
        print("="*60)
        print("DATASET SETUP")
        print("="*60)

        # Step 1: Verify source
        if not self.verify_source_structure():
            return False

        # Step 2: Setup working dataset
        if use_symlinks:
            if not self.create_symlinks():
                print("⚠️  Falling back to copying files...")
                if not self.setup_working_dataset():
                    return False
        else:
            if not self.setup_working_dataset():
                return False

        # Step 3: Create YOLO config
        self.create_yolo_config()

        # Step 4: Verify working dataset
        stats = self.verify_working_dataset()

        print("\n" + "="*60)
        print("✅ DATASET SETUP COMPLETE!")
        print("="*60)

        return True


def main():
    """Main function for dataset management"""
    import argparse

    parser = argparse.ArgumentParser(description="Manage local dataset")
    parser.add_argument("--source", type=str, help="Path to source dataset")
    parser.add_argument("--target", type=str, help="Path to working directory")
    parser.add_argument("--symlinks", action="store_true", help="Use symbolic links instead of copying")
    parser.add_argument("--verify-only", action="store_true", help="Only verify, don't copy")

    args = parser.parse_args()

    manager = DatasetManager(
        source_path=args.source,
        target_path=args.target
    )

    if args.verify_only:
        manager.verify_source_structure()
    else:
        manager.setup_dataset(use_symlinks=args.symlinks)


if __name__ == "__main__":
    main()