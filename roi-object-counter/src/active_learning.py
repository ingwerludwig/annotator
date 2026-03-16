"""
Active Learning Pipeline for ROI Object Counter

Orchestrates the train -> inference -> update-defaults loop:
1. Collects labeled data from a specific labeler
2. Prepares a YOLO training dataset (with ROI cropping)
3. Trains/fine-tunes the model
4. Runs inference on ALL images
5. Saves predictions to labels/default/ for the annotation UI

Usage:
    python -m src.active_learning \
        --dataset_dir=/dataset \
        --labeler_name=alice \
        --local_crops_path=configs/local-crops.txt \
        --pretrained_weights=yolov8m.pt \
        --epochs=50
"""

import argparse
import os
import random
import shutil
import yaml
import torch
from pathlib import Path
from glob import glob

from src.train import train_yolo
from src.inference import get_bboxes
from utils.common import find_all, get_basename, load_roi_bboxes, to_cartesian_coords, load_yolo_bboxes
from utils.common_cv import load_rgb, save_rgb
from utils.frame_proxies import crop_roi


def collect_labeled_samples(labels_dir, labeler_name):
    """Returns list of sample_ids that have non-empty annotations from this labeler.
    Empty .txt files (deleted annotations) are excluded from training and from the
    inference skip-list so the model can predict on them."""
    labeler_dir = os.path.join(labels_dir, labeler_name)
    if not os.path.exists(labeler_dir):
        raise FileNotFoundError(f"No labels found for labeler '{labeler_name}' at {labeler_dir}")

    label_files = glob(os.path.join(labeler_dir, "*.txt"))
    sample_ids = [
        get_basename(f) for f in label_files
        if os.path.getsize(f) > 0  # skip empty files (deleted annotations)
    ]
    skipped = len(label_files) - len(sample_ids)
    if skipped:
        print(f"Skipped {skipped} empty label files (deleted annotations) — these will be predicted on")
    print(f"Found {len(sample_ids)} labeled samples with annotations from labeler '{labeler_name}'")
    return sample_ids


def find_image_path(images_dir, sample_id):
    """Find the actual image path for a sample_id (supports .png and .jpg)."""
    for ext in [".png", ".jpg"]:
        path = os.path.join(images_dir, f"{sample_id}{ext}")
        if os.path.exists(path):
            return path
    return None


def prepare_full_image_dataset(images_dir, labels_dir, labeler_name, sample_ids, output_dir):
    """Fallback dataset preparation using full images (no ROI cropping)."""
    import shutil as _shutil
    out_images = os.path.join(output_dir, "images")
    out_labels = os.path.join(output_dir, "labels")

    if os.path.exists(output_dir):
        _shutil.rmtree(output_dir)

    for split in ["train", "val"]:
        Path(os.path.join(out_images, split)).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(out_labels, split)).mkdir(parents=True, exist_ok=True)

    random.shuffle(sample_ids)
    split_idx = max(1, int(len(sample_ids) * 0.8))
    splits = {"train": sample_ids[:split_idx], "val": sample_ids[split_idx:]}

    for split_name, split_ids in splits.items():
        for sample_id in split_ids:
            image_path = find_image_path(images_dir, sample_id)
            bbox_path = os.path.join(labels_dir, labeler_name, f"{sample_id}.txt")
            if image_path is None or not os.path.exists(bbox_path):
                continue
            ext = os.path.splitext(image_path)[1]
            _shutil.copy(image_path, os.path.join(out_images, split_name, f"{sample_id}{ext}"))
            _shutil.copy(bbox_path, os.path.join(out_labels, split_name, f"{sample_id}.txt"))

    train_count = len(os.listdir(os.path.join(out_images, "train")))
    val_count = len(os.listdir(os.path.join(out_images, "val")))
    print(f"Dataset prepared (full images): {train_count} train, {val_count} val")
    return output_dir


def prepare_cropped_dataset(images_dir, labels_dir, labeler_name, sample_ids, output_dir, local_crops_path):
    """
    Prepare a cropped YOLO dataset from labeled data.
    Crops each image into ROI regions and transforms labels to local coordinates.
    Creates train/val split.
    Falls back to full-image dataset if crops file is missing or produces 0 crops.
    """
    if not os.path.exists(local_crops_path):
        print(f"Crops file not found at '{local_crops_path}', using full images instead.")
        return prepare_full_image_dataset(images_dir, labels_dir, labeler_name, sample_ids, output_dir)

    cropped_images_dir = os.path.join(output_dir, "images")
    cropped_labels_dir = os.path.join(output_dir, "labels")

    # Clean previous dataset
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    for split in ["train", "val"]:
        Path(os.path.join(cropped_images_dir, split)).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(cropped_labels_dir, split)).mkdir(parents=True, exist_ok=True)

    # Train/val split (80/20)
    random.shuffle(sample_ids)
    split_idx = max(1, int(len(sample_ids) * 0.8))
    splits = {
        "train": sample_ids[:split_idx],
        "val": sample_ids[split_idx:],
    }

    local_crop_boxes = None

    for split_name, split_ids in splits.items():
        for sample_id in split_ids:
            image_path = find_image_path(images_dir, sample_id)
            bbox_path = os.path.join(labels_dir, labeler_name, f"{sample_id}.txt")

            if image_path is None or not os.path.exists(bbox_path):
                continue

            frame = load_rgb(image_path)
            im_height, im_width = frame.shape[:2]

            if local_crop_boxes is None:
                local_crop_boxes = load_roi_bboxes(local_crops_path)
                local_crop_boxes = {k: to_cartesian_coords(v, im_width, im_height) for k, v in local_crop_boxes.items()}

            yolo_bboxes = load_yolo_bboxes(bbox_path)
            frame_roi, bbox_roi = crop_roi(local_crop_boxes, frame, yolo_bboxes)

            n_crops = len(local_crop_boxes)
            for i in range(n_crops):
                region_id = f"{i:02d}"
                if len(bbox_roi[i]) > 0:
                    out_img = os.path.join(cropped_images_dir, split_name, f"{sample_id}_{region_id}.png")
                    out_lbl = os.path.join(cropped_labels_dir, split_name, f"{sample_id}_{region_id}.txt")

                    save_rgb(out_img, frame_roi[i])

                    annotation_txt = ""
                    for bbox in bbox_roi[i]:
                        try:
                            yolo_coords = [f"{x:.4f}" for x in bbox[1:]]
                            annotation_txt += f"{int(bbox[0])} {' '.join(yolo_coords)}\n"
                        except ValueError:
                            continue

                    with open(out_lbl, "w") as f:
                        f.write(annotation_txt)

    train_count = len(glob(os.path.join(cropped_images_dir, "train", "*.png")))
    val_count = len(glob(os.path.join(cropped_images_dir, "val", "*.png")))
    print(f"Dataset prepared: {train_count} train crops, {val_count} val crops")

    # If ROI cropping produced nothing, fall back to full images
    if train_count == 0:
        print("ROI cropping produced 0 crops. Falling back to full images.")
        return prepare_full_image_dataset(images_dir, labels_dir, labeler_name, sample_ids, output_dir)

    return output_dir


def create_dataset_yaml(output_dir, named_labels_path):
    """Create the dataset.yaml file required by ultralytics for training."""
    class_names = yaml.safe_load(open(named_labels_path, "r"))

    # class_names is like {"0": "idle-bucket", "1": "touched-bucket"}
    nc = len(class_names)
    names = [class_names[str(i)] for i in range(nc)]

    dataset_config = {
        "path": os.path.abspath(output_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": nc,
        "names": names,
    }

    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(dataset_config, f, default_flow_style=False)

    print(f"Dataset YAML created at {yaml_path}")
    return yaml_path


def run_inference_simple(images_dir, ckpt_path, default_labels_dir, skip_ids, predict_ids=None):
    """Run YOLO inference on full images (no ROI cropping).
    If predict_ids is given, only predict those specific images.
    Otherwise, predict all images not in skip_ids."""
    from ultralytics import YOLO
    from utils.common import to_yolo_coords

    model = YOLO(ckpt_path)
    Path(default_labels_dir).mkdir(parents=True, exist_ok=True)

    image_paths = find_image_path_all(images_dir)
    if predict_ids:
        predict_set = set(predict_ids)
        image_paths = [p for p in image_paths if get_basename(p) in predict_set]
        print(f"Batch-mode inference: predicting {len(image_paths)} specified images.")
    else:
        image_paths = [p for p in image_paths if get_basename(p) not in skip_ids]
        print(f"Running full-image inference on {len(image_paths)} images (skipping {len(skip_ids)} annotated)...")

    for image_path in image_paths:
        results = model(image_path, verbose=False)
        sample_id = get_basename(image_path)
        annotation_txt = ""

        import cv2 as _cv2
        frame = _cv2.imread(image_path)
        im_height, im_width = frame.shape[:2]

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                class_id = int(box.cls[0])
                cx, cy, bw, bh = to_yolo_coords(im_width, im_height, (x1, y1, x2, y2))
                annotation_txt += f"{class_id} {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}\n"

        with open(os.path.join(default_labels_dir, f"{sample_id}.txt"), "w") as f:
            f.write(annotation_txt)

    print(f"Predictions saved to {default_labels_dir}")


def find_image_path_all(images_dir):
    """Return all image paths in a directory."""
    from utils.common import find_all
    return find_all(images_dir, [".png", ".jpg"])


def run_inference_on_remaining(images_dir, ckpt_path, default_labels_dir, local_crops_path, labeled_ids, predict_ids=None):
    """Run inference on un-annotated images and save predictions to labels/default/.
    If predict_ids is set, only those specific images are predicted (batch mode)."""

    if not os.path.exists(local_crops_path):
        print(f"Crops file not found at '{local_crops_path}', using full-image inference.")
        run_inference_simple(images_dir, ckpt_path, default_labels_dir, set(labeled_ids), predict_ids=predict_ids)
        return

    class InferenceArgs:
        pass

    args = InferenceArgs()
    args.in_folder = images_dir
    args.ckpt_path = ckpt_path
    args.out_folder = default_labels_dir
    args.local_crops_path = local_crops_path
    args.skip_ids = set(labeled_ids)

    Path(default_labels_dir).mkdir(parents=True, exist_ok=True)
    print(f"Running inference on remaining (un-annotated) images in {images_dir}...")
    print(f"Skipping {len(labeled_ids)} already-annotated images.")
    get_bboxes(args)
    print(f"Predictions saved to {default_labels_dir}")


def run_training_only(args):
    """Train the model only (no inference). Steps 1-4 of run_pipeline."""
    dataset_dir = args.dataset_dir
    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")
    named_labels_path = os.path.join(dataset_dir, "named_labels.yaml")
    working_dir = os.path.join(dataset_dir, "active_learning_workspace")

    print("\n=== Step 1: Collecting labeled samples ===")
    sample_ids = collect_labeled_samples(labels_dir, args.labeler_name)
    if len(sample_ids) == 0:
        print("No labeled samples found. Please annotate some images first.")
        return

    print("\n=== Step 2: Preparing training dataset ===")
    prepare_cropped_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        labeler_name=args.labeler_name,
        sample_ids=sample_ids,
        output_dir=working_dir,
        local_crops_path=args.local_crops_path,
    )

    print("\n=== Step 3: Creating dataset configuration ===")
    dataset_yaml = create_dataset_yaml(working_dir, named_labels_path)

    print("\n=== Step 4: Training model ===")
    device = args.device
    if not torch.cuda.is_available():
        device = "cpu"
        print("CUDA not available, using CPU")

    train_yolo(
        data_yaml_path=dataset_yaml,
        model_weights_path=args.pretrained_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=device,
    )

    runs_dir = "runs/detect"
    best_weights = None
    if os.path.exists(runs_dir):
        train_dirs = sorted(glob(os.path.join(runs_dir, "train*")), key=os.path.getmtime)
        if train_dirs:
            candidate = os.path.join(train_dirs[-1], "weights", "best.pt")
            if os.path.exists(candidate):
                best_weights = candidate

    if best_weights is None:
        raise RuntimeError(
            "Training completed but best.pt was not found. "
            "Check GPU/CUDA compatibility and training logs."
        )

    print(f"\n=== Training Complete ===")
    print(f"  - Trained on: {len(sample_ids)} labeled images")
    print(f"  - Best weights: {best_weights}")


def run_inference_only(args):
    """Run inference using the most recently trained weights (no training)."""
    dataset_dir = args.dataset_dir
    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")

    # Find latest best.pt from training runs
    runs_dir = "runs/detect"
    best_weights = None
    if os.path.exists(runs_dir):
        train_dirs = sorted(glob(os.path.join(runs_dir, "train*")), key=os.path.getmtime)
        if train_dirs:
            candidate = os.path.join(train_dirs[-1], "weights", "best.pt")
            if os.path.exists(candidate):
                best_weights = candidate

    if best_weights is None:
        raise RuntimeError("No trained model found. Please run training first.")

    print(f"Using weights: {best_weights}")

    labeled_ids = collect_labeled_samples(labels_dir, args.labeler_name)
    predict_ids = getattr(args, "predict_ids", None) or None
    default_labels_dir = os.path.join(labels_dir, "default")

    mode_label = f"batch of {len(predict_ids)} images" if predict_ids else "all remaining un-annotated images"
    print(f"\n=== Running inference on {mode_label} ===")

    run_inference_on_remaining(
        images_dir=images_dir,
        ckpt_path=best_weights,
        default_labels_dir=default_labels_dir,
        local_crops_path=args.local_crops_path,
        labeled_ids=labeled_ids,
        predict_ids=predict_ids,
    )

    print(f"=== Inference Complete ===")
    print(f"  - Weights: {best_weights}")
    print(f"  - Predictions saved to: {default_labels_dir}")
    print(f"  - Mode: {mode_label}")


def run_pipeline(args):
    """Main active learning pipeline."""
    dataset_dir = args.dataset_dir
    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")
    named_labels_path = os.path.join(dataset_dir, "named_labels.yaml")
    working_dir = os.path.join(dataset_dir, "active_learning_workspace")

    # Step 1: Collect labeled samples
    print("\n=== Step 1: Collecting labeled samples ===")
    sample_ids = collect_labeled_samples(labels_dir, args.labeler_name)
    if len(sample_ids) == 0:
        print("No labeled samples found. Please annotate some images first.")
        return

    # Step 2: Prepare cropped training dataset
    print("\n=== Step 2: Preparing cropped training dataset ===")
    prepare_cropped_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        labeler_name=args.labeler_name,
        sample_ids=sample_ids,
        output_dir=working_dir,
        local_crops_path=args.local_crops_path,
    )

    # Step 3: Create dataset YAML
    print("\n=== Step 3: Creating dataset configuration ===")
    dataset_yaml = create_dataset_yaml(working_dir, named_labels_path)

    # Step 4: Train the model
    print("\n=== Step 4: Training model ===")
    device = args.device
    if not torch.cuda.is_available():
        device = "cpu"
        print("CUDA not available, using CPU")

    train_yolo(
        data_yaml_path=dataset_yaml,
        model_weights_path=args.pretrained_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=device,
    )
    print("Training completed.")

    # Step 5: Find the best weights from training
    # Ultralytics saves to runs/detect/trainN/weights/best.pt
    runs_dir = "runs/detect"
    best_weights = None
    if os.path.exists(runs_dir):
        train_dirs = sorted(glob(os.path.join(runs_dir, "train*")), key=os.path.getmtime)
        if train_dirs:
            candidate = os.path.join(train_dirs[-1], "weights", "best.pt")
            if os.path.exists(candidate):
                best_weights = candidate

    if best_weights is None:
        raise RuntimeError(
            "Training completed but best.pt was not found. "
            "Check GPU/CUDA compatibility and training logs."
        )
    print(f"Best weights found at: {best_weights}")

    # Step 6: Run inference -> labels/default/
    predict_ids = getattr(args, "predict_ids", None) or None
    mode_label = f"batch of {len(predict_ids)} images" if predict_ids else "all remaining un-annotated images"
    print(f"\n=== Step 5: Running inference on {mode_label} ===")
    default_labels_dir = os.path.join(labels_dir, "default")
    run_inference_on_remaining(
        images_dir=images_dir,
        ckpt_path=best_weights,
        default_labels_dir=default_labels_dir,
        local_crops_path=args.local_crops_path,
        labeled_ids=sample_ids,
        predict_ids=predict_ids,
    )

    print("\n=== Active Learning Pipeline Complete ===")
    print(f"  - Trained on: {len(sample_ids)} labeled images")
    print(f"  - Best weights: {best_weights}")
    print(f"  - Predictions saved to: {default_labels_dir}")
    print(f"  - Mode: {mode_label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Active Learning Pipeline")

    parser.add_argument("--dataset_dir", required=True,
                        help="Root dataset directory (contains images/, labels/, named_labels.yaml)")
    parser.add_argument("--labeler_name", required=True,
                        help="Name of the labeler whose annotations to use for training")
    parser.add_argument("--local_crops_path", default="configs/local-crops.txt",
                        help="Path to the local crops config file")
    parser.add_argument("--pretrained_weights", default="yolov8m.pt",
                        help="Path to pretrained model weights (use previous best.pt for fine-tuning)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size for training")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device index")

    args = parser.parse_args()
    run_pipeline(args)
