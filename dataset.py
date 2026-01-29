import fiftyone as fo
import fiftyone.zoo as foz
import os
import shutil

classes = ["person", "bicycle"]
export_dir = "./coco_dataset"

if os.path.exists(export_dir):
    shutil.rmtree(export_dir)

# 1. Load and Export Train Split
print("Loading and exporting 'train' split...")
train_dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    max_samples=500,
    classes=classes
)

train_dataset.export(
    export_dir=export_dir,
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    classes=classes,
    split="train"
)

# 2. Load and Export Validation Split
print("Loading and exporting 'validation' split...")
val_dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    label_types=["detections"],
    max_samples=100,
    classes=classes
)

val_dataset.export(
    export_dir=export_dir,
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    classes=classes,
    split="val"
)

print(f"Export complete. Dataset located in {export_dir}")
