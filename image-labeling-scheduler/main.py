from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from pathlib import Path
from schemas import BatchRequest, ApiImagePayload, ImageIdRequest, SaveAnnotationRequest, TrainRequest, ReviewBatchRequest, ExportCOCORequest, InferenceRequest, PeekBatchRequest, BatchAtOffsetRequest
from fastapi.staticfiles import StaticFiles
from utils import find_all_samples, load_sample, sample_path_to_id, get_image_dimension, to_yolo_coords, to_cartesian_coords
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from labeler_scheduler import SimpleScheduler as Scheduler
import os
import yaml
import requests as http_requests
import threading

app_config = yaml.safe_load(open("config.yaml"))
OVERLAP_PCT = app_config.get("OVERLAP_PCT", 0.1)

# These directories need to be defined
DATASET_DIR = app_config.get("DATASET_DIR", None)
IMAGES_DIR = app_config.get("IMAGES_DIR", None)
LABELS_DIR = app_config.get("LABELS_DIR", None)

# Active learning config
ROI_COUNTER_URL = app_config.get("ROI_COUNTER_URL", "http://roi-object-counter:80")
LOCAL_CROPS_PATH = app_config.get("LOCAL_CROPS_PATH", "configs/local-crops.txt")
DEFAULT_PRETRAINED_WEIGHTS = app_config.get("PRETRAINED_WEIGHTS", "yolov8m.pt")
DEFAULT_TRAINING_EPOCHS = app_config.get("TRAINING_EPOCHS", 50)
TRAINING_IMGSZ = app_config.get("TRAINING_IMGSZ", 640)

# Training state tracker
training_state = {"status": "idle", "message": ""}

# Inference state tracker
inference_state = {"status": "idle", "message": ""}

# Prediction undo/redo stacks
# undo_stack: list of image_id lists (each entry = one predict operation)
# redo_stack: list of {"image_ids": [...], "contents": {id: str}} for restore
prediction_undo_stack: list = []
prediction_redo_stack: list = []

app = FastAPI()
scheduler = Scheduler(image_data_dir=IMAGES_DIR, labeled_data_dir=LABELS_DIR, overlap_pct=OVERLAP_PCT)

app.add_middleware(CORSMiddleware,
    allow_origins=["*"],  # Allow all origins, ONLY FOR LOCAL DEPLOYMENTS!!!
    allow_credentials=True,  # Allow cookies and authorization headers
    allow_methods=["*"],  # Allow all methods (GET, POST, PUT, DELETE, OPTIONS, etc.)
    allow_headers=["*"],  # Allow all headers
)

# Mount the image folder
app.mount("/static", StaticFiles(directory=DATASET_DIR))

@app.get("/")
def index():
    return "Alive!"

@app.post("/get_batch/")
async def get_batch(request: BatchRequest):
    labeler_name = request.labeler_name
    batch_size = request.batch_size

    batch_ids = scheduler.generate(labeler_name, batch_size)
    total_labeled_count = scheduler.get_count(labeler_name)

    # No more items to label
    if batch_ids is None:
        return {"payloads": [], "total_labeled_count": total_labeled_count}

    response_payload = []
    for sample_id in batch_ids:
        sample = load_sample(sample_id, labeler_name, DATASET_DIR, IMAGES_DIR, LABELS_DIR)
        response_payload.append(ApiImagePayload(**sample))

    return { "payloads": response_payload, "total_labeled_count": total_labeled_count }

@app.post("/get_labeled_batch/")
async def get_labeled_batch(request: ReviewBatchRequest):
    labeler_name = request.labeler_name
    batch_size = request.batch_size
    offset = request.offset

    batch_ids, total_labeled_count = scheduler.generate_review(labeler_name, batch_size, offset)

    if batch_ids is None:
        return {"payloads": [], "total_labeled_count": total_labeled_count}

    response_payload = []
    for sample_id in batch_ids:
        sample = load_sample(sample_id, labeler_name, DATASET_DIR, IMAGES_DIR, LABELS_DIR)
        if sample is not None:
            response_payload.append(ApiImagePayload(**sample))

    return { "payloads": response_payload, "total_labeled_count": total_labeled_count }

@app.post("/get_image/")
async def get_image(request: ImageIdRequest):
    sample = load_sample(request.image_id, request.labeler_name, DATASET_DIR, IMAGES_DIR, LABELS_DIR)
    if sample is None:
        return JSONResponse(content={"error": "Image not found"}, status_code=404)
    return ApiImagePayload(**sample)


@app.post("/save_annotations/")
async def save_annotations(request: SaveAnnotationRequest):
    labeler_name = request.labeler_name
    annotations = request.annotations

    class_names = yaml.safe_load(open(f"{DATASET_DIR}/named_labels.yaml", "r"))
    reverse_map_class_names = {v:k for k, v in class_names.items()}

    labeler_dir = f"{LABELS_DIR}/{labeler_name}"
    Path(labeler_dir).mkdir(parents=True, exist_ok=True)

    for annotation in annotations:
        sample_id = annotation.id

        # Load image to get the image dimension
        im_width, im_height = get_image_dimension(sample_id, IMAGES_DIR)

        boxes = annotation.boxes
        sample_annotation = ""
        for box in boxes:
            label = reverse_map_class_names.get(box.label, "-1")
            x1 = box.x1
            y1 = box.y1
            x2 = box.x2
            y2 = box.y2
            # print("saved -->", x1, y1, x2, y2)
            cx, cy, bw, bh = to_yolo_coords((x1, y1, x2, y2), im_width, im_height)
            sample_annotation += "{} {} {} {} {}\n".format(label, cx, cy, bw, bh)

        filepath = f"{LABELS_DIR}/{labeler_name}/{sample_id}.txt"
        if sample_annotation.strip():
            with open(filepath, "w") as f:
                f.write(sample_annotation)
        else:
            # No boxes → delete the file so this image returns to the unannotated pool
            if os.path.exists(filepath):
                os.remove(filepath)

    return JSONResponse(
        content={"message": "Annotations saved successfully","success":True,},
        status_code=status.HTTP_200_OK
    )


def _call_training_service(labeler_name, pretrained_weights, epochs):
    """Call the roi-object-counter training service via HTTP."""
    global training_state
    training_state = {"status": "running", "message": f"Training with {labeler_name}'s labels..."}

    try:
        response = http_requests.post(
            f"{ROI_COUNTER_URL}/trigger_training/",
            json={
                "dataset_dir": DATASET_DIR,
                "labeler_name": labeler_name,
                "local_crops_path": LOCAL_CROPS_PATH,
                "pretrained_weights": pretrained_weights,
                "epochs": epochs,
                "imgsz": TRAINING_IMGSZ,
            },
            timeout=30,
        )

        if response.status_code == 202:
            # Training started on the remote service, now poll for completion
            import time
            while True:
                time.sleep(15)
                try:
                    status_resp = http_requests.get(f"{ROI_COUNTER_URL}/training_status/", timeout=10)
                    remote_status = status_resp.json()

                    if remote_status["status"] == "completed":
                        training_state = {"status": "completed", "message": remote_status["message"]}
                        break
                    elif remote_status["status"] == "failed":
                        training_state = {"status": "failed", "message": remote_status["message"]}
                        break
                    # else still running, keep polling
                except Exception:
                    pass  # Network hiccup, keep polling

        elif response.status_code == 409:
            training_state = {"status": "running", "message": "Training already in progress on the training service."}
        else:
            training_state = {"status": "failed", "message": f"Training service returned: {response.text}"}

    except http_requests.ConnectionError:
        training_state = {"status": "failed", "message": "Cannot connect to training service (roi-object-counter). Is it running?"}
    except Exception as e:
        training_state = {"status": "failed", "message": f"Training error: {str(e)}"}


def _call_inference_service(labeler_name, predict_ids=None):
    """Call the roi-object-counter inference service via HTTP."""
    global inference_state, prediction_undo_stack, prediction_redo_stack

    inference_state = {"status": "running", "message": f"Running inference..."}

    # Compute the IDs that will be predicted (for undo tracking)
    if predict_ids:
        predicted_ids = list(predict_ids)
    else:
        # All unlabeled images will be predicted
        predicted_ids = list(scheduler.generate_pool(labeler_name))

    try:
        response = http_requests.post(
            f"{ROI_COUNTER_URL}/trigger_inference/",
            json={
                "dataset_dir": DATASET_DIR,
                "labeler_name": labeler_name,
                "local_crops_path": LOCAL_CROPS_PATH,
                "predict_ids": predict_ids or [],
            },
            timeout=30,
        )

        if response.status_code == 202:
            import time
            while True:
                time.sleep(10)
                try:
                    status_resp = http_requests.get(f"{ROI_COUNTER_URL}/inference_status/", timeout=10)
                    remote_status = status_resp.json()

                    if remote_status["status"] == "completed":
                        inference_state = {"status": "completed", "message": remote_status["message"]}
                        # Push to undo stack, clear redo stack (new prediction invalidates redo history)
                        prediction_undo_stack.append(predicted_ids)
                        prediction_redo_stack.clear()
                        break
                    elif remote_status["status"] == "failed":
                        inference_state = {"status": "failed", "message": remote_status["message"]}
                        break
                except Exception:
                    pass  # Network hiccup, keep polling

        elif response.status_code == 409:
            inference_state = {"status": "running", "message": "Inference already in progress on the inference service."}
        else:
            inference_state = {"status": "failed", "message": f"Inference service returned: {response.text}"}

    except http_requests.ConnectionError:
        inference_state = {"status": "failed", "message": "Cannot connect to inference service (roi-object-counter). Is it running?"}
    except Exception as e:
        inference_state = {"status": "failed", "message": f"Inference error: {str(e)}"}


@app.post("/trigger_training/")
async def trigger_training(request: TrainRequest):
    global training_state

    if training_state["status"] == "running":
        return JSONResponse(
            content={"success": False, "message": "Training is already in progress."},
            status_code=status.HTTP_409_CONFLICT,
        )

    labeler_name = request.labeler_name
    pretrained_weights = request.pretrained_weights or DEFAULT_PRETRAINED_WEIGHTS
    epochs = request.epochs or DEFAULT_TRAINING_EPOCHS

    # Verify labeler has annotations
    labeler_dir = f"{LABELS_DIR}/{labeler_name}"
    if not os.path.exists(labeler_dir) or len(os.listdir(labeler_dir)) == 0:
        return JSONResponse(
            content={"success": False, "message": f"No annotations found for labeler '{labeler_name}'."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    # Launch training call in background thread
    thread = threading.Thread(
        target=_call_training_service,
        args=(labeler_name, pretrained_weights, epochs),
        daemon=True,
    )
    thread.start()

    return JSONResponse(
        content={"success": True, "message": "Training started."},
        status_code=status.HTTP_202_ACCEPTED,
    )


@app.get("/training_status/")
async def get_training_status():
    return training_state


@app.post("/trigger_inference/")
async def trigger_inference(request: InferenceRequest):
    global inference_state

    if inference_state["status"] == "running":
        return JSONResponse(
            content={"success": False, "message": "Inference is already in progress."},
            status_code=status.HTTP_409_CONFLICT,
        )

    labeler_name = request.labeler_name
    predict_ids = request.predict_ids if request.predict_ids else None

    thread = threading.Thread(
        target=_call_inference_service,
        args=(labeler_name, predict_ids),
        daemon=True,
    )
    thread.start()

    return JSONResponse(
        content={"success": True, "message": "Inference started."},
        status_code=status.HTTP_202_ACCEPTED,
    )


@app.get("/inference_status/")
async def get_inference_status():
    return {**inference_state, "can_undo": len(prediction_undo_stack) > 0, "can_redo": len(prediction_redo_stack) > 0}


@app.post("/peek_batch/")
async def peek_batch(request: PeekBatchRequest):
    """Return the next batch IDs without changing scheduler state.
    Uses sorted order for determinism."""
    pool = scheduler.generate_pool(request.labeler_name)
    if not pool:
        return {"image_ids": []}
    pool_sorted = sorted(pool)
    ids = pool_sorted[:request.batch_size]
    return {"image_ids": ids}


@app.post("/undo_predictions/")
async def undo_predictions():
    """Delete the most recent prediction files from labels/default/. Save contents for redo."""
    global prediction_undo_stack, prediction_redo_stack

    if not prediction_undo_stack:
        return JSONResponse(
            content={"success": False, "message": "Nothing to undo."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    image_ids = prediction_undo_stack.pop()
    default_labels_dir = f"{LABELS_DIR}/default"

    contents = {}
    deleted = []
    for image_id in image_ids:
        filepath = f"{default_labels_dir}/{image_id}.txt"
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                contents[image_id] = f.read()
            os.remove(filepath)
            deleted.append(image_id)

    prediction_redo_stack.append({"image_ids": image_ids, "contents": contents})

    return JSONResponse(content={
        "success": True,
        "message": f"Undid predictions for {len(deleted)} images.",
        "deleted_ids": deleted,
        "can_undo": len(prediction_undo_stack) > 0,
        "can_redo": len(prediction_redo_stack) > 0,
    })


@app.post("/redo_predictions/")
async def redo_predictions():
    """Restore the most recently undone prediction files to labels/default/."""
    global prediction_undo_stack, prediction_redo_stack

    if not prediction_redo_stack:
        return JSONResponse(
            content={"success": False, "message": "Nothing to redo."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    entry = prediction_redo_stack.pop()
    image_ids = entry["image_ids"]
    contents = entry["contents"]
    default_labels_dir = f"{LABELS_DIR}/default"

    Path(default_labels_dir).mkdir(parents=True, exist_ok=True)
    restored = []
    for image_id, content in contents.items():
        filepath = f"{default_labels_dir}/{image_id}.txt"
        with open(filepath, "w") as f:
            f.write(content)
        restored.append(image_id)

    prediction_undo_stack.append(image_ids)

    return JSONResponse(content={
        "success": True,
        "message": f"Restored predictions for {len(restored)} images.",
        "restored_ids": restored,
        "can_undo": len(prediction_undo_stack) > 0,
        "can_redo": len(prediction_redo_stack) > 0,
    })


@app.get("/images_status/")
async def images_status(labeler_name: str):
    """Return all images in sorted order with their annotation status."""
    all_images = sorted(scheduler.samples)
    labeled = set(scheduler.get_labeled(labeler_name))
    return {
        "images": [
            {"id": img_id, "annotated": img_id in labeled}
            for img_id in all_images
        ],
        "total": len(all_images),
    }


@app.post("/get_batch_at_offset/")
async def get_batch_at_offset(request: BatchAtOffsetRequest):
    """Return a batch of images from the sorted full image list at a given offset."""
    all_images = sorted(scheduler.samples)
    start = request.offset
    end = min(start + request.batch_size, len(all_images))
    batch_ids = all_images[start:end]

    if not batch_ids:
        return {"payloads": [], "total_labeled_count": scheduler.get_count(request.labeler_name)}

    response_payload = []
    for sample_id in batch_ids:
        sample = load_sample(sample_id, request.labeler_name, DATASET_DIR, IMAGES_DIR, LABELS_DIR)
        if sample is not None:
            response_payload.append(ApiImagePayload(**sample))

    return {"payloads": response_payload, "total_labeled_count": scheduler.get_count(request.labeler_name)}


@app.post("/export_coco/")
async def export_coco(request: ExportCOCORequest):
    import json

    labeler_name = request.labeler_name
    labeler_dir = f"{LABELS_DIR}/{labeler_name}"

    if not os.path.exists(labeler_dir):
        return JSONResponse(
            content={"success": False, "message": f"No annotations found for labeler '{labeler_name}'.", "output_path": ""},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    # Load class names
    class_names = yaml.safe_load(open(f"{DATASET_DIR}/named_labels.yaml", "r"))
    categories = [{"id": int(k), "name": v, "supercategory": "none"} for k, v in class_names.items()]

    images = []
    annotations = []
    annotation_id = 1

    label_files = find_all_samples(labeler_dir, [".txt"])
    label_files.sort()

    for label_path in label_files:
        sample_id = sample_path_to_id(label_path, labeler_dir)
        image_id = len(images) + 1

        # Find image file
        im_width, im_height = get_image_dimension(sample_id, IMAGES_DIR)
        if im_width is None:
            continue

        # Find the actual filename for file_name field
        ext = "png"
        if not os.path.exists(f"{IMAGES_DIR}/{sample_id}.png"):
            ext = "jpg"

        images.append({
            "id": image_id,
            "file_name": f"{sample_id}.{ext}",
            "width": im_width,
            "height": im_height,
        })

        # Parse YOLO labels → COCO bbox [x, y, w, h] in pixels
        with open(label_path, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

            # Convert YOLO (normalized cx,cy,w,h) → COCO (x,y,w,h) in pixels
            w_px = bw * im_width
            h_px = bh * im_height
            x_px = (cx * im_width) - (w_px / 2)
            y_px = (cy * im_height) - (h_px / 2)
            area = w_px * h_px

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [round(x_px, 2), round(y_px, 2), round(w_px, 2), round(h_px, 2)],
                "area": round(area, 2),
                "iscrowd": 0,
            })
            annotation_id += 1

    coco_output = {
        "info": {"description": f"Exported from labeling tool — labeler: {labeler_name}"},
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }

    exports_dir = f"{DATASET_DIR}/exports"
    Path(exports_dir).mkdir(parents=True, exist_ok=True)
    output_path = f"{exports_dir}/{labeler_name}_coco.json"

    with open(output_path, "w") as f:
        json.dump(coco_output, f, indent=2)

    return JSONResponse(content={
        "success": True,
        "message": f"Exported {len(images)} images and {len(annotations)} annotations.",
        "output_path": output_path,
    })
