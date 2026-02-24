import os
import random
import shutil

# CHANGE THESE PATHS
SOURCE_DIR = "randomized_dataset"
TARGET_DIR = "randomized_dataset_10_percent"

SPLITS = ["train", "val", "test"]
SAMPLE_RATIO = 0.10   # 10%

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

for split in SPLITS:
    src_img_dir = os.path.join(SOURCE_DIR, split, "images")
    src_lbl_dir = os.path.join(SOURCE_DIR, split, "labels")

    dst_img_dir = os.path.join(TARGET_DIR, split, "images")
    dst_lbl_dir = os.path.join(TARGET_DIR, split, "labels")

    ensure_dir(dst_img_dir)
    ensure_dir(dst_lbl_dir)

    # List all images
    images = [
        f for f in os.listdir(src_img_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    random.shuffle(images)
    sample_count = int(len(images) * SAMPLE_RATIO)
    sampled_images = images[:sample_count]

    print(f"{split}: Selecting {sample_count} / {len(images)} images")

    for img_name in sampled_images:
        img_src = os.path.join(src_img_dir, img_name)
        lbl_name = os.path.splitext(img_name)[0] + ".txt"
        lbl_src = os.path.join(src_lbl_dir, lbl_name)

        # Copy image
        shutil.copy2(img_src, dst_img_dir)

        # Copy label if exists
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, dst_lbl_dir)
        else:
            print(f"⚠️ Missing label for {img_name}")
