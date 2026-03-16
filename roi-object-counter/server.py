"""
FastAPI wrapper for the active learning pipeline.
Exposes training-only and inference-only endpoints so they can be triggered separately.
"""

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import threading

app = FastAPI()

app.add_middleware(CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

training_state = {"status": "idle", "message": ""}
inference_state = {"status": "idle", "message": ""}


class TrainRequest(BaseModel):
    dataset_dir: str
    labeler_name: str
    local_crops_path: str = "configs/local-crops.txt"
    pretrained_weights: str = "yolov8m.pt"
    epochs: int = 50
    imgsz: int = 640
    device: int = 0


class InferenceRequest(BaseModel):
    dataset_dir: str
    labeler_name: str
    local_crops_path: str = "configs/local-crops.txt"
    predict_ids: list = []  # Empty = all remaining unlabeled images


def _run_training(request: TrainRequest):
    global training_state
    training_state = {"status": "running", "message": f"Training with {request.labeler_name}'s labels..."}

    try:
        from src.active_learning import run_training_only

        class Args:
            pass

        args = Args()
        args.dataset_dir = request.dataset_dir
        args.labeler_name = request.labeler_name
        args.local_crops_path = request.local_crops_path
        args.pretrained_weights = request.pretrained_weights
        args.epochs = request.epochs
        args.imgsz = request.imgsz
        args.device = request.device

        run_training_only(args)
        training_state = {"status": "completed", "message": "Training completed successfully."}

    except Exception as e:
        training_state = {"status": "failed", "message": f"Training failed: {str(e)}"}


def _run_inference(request: InferenceRequest):
    global inference_state
    n = len(request.predict_ids) if request.predict_ids else "all"
    inference_state = {"status": "running", "message": f"Running inference on {n} images..."}

    try:
        from src.active_learning import run_inference_only

        class Args:
            pass

        args = Args()
        args.dataset_dir = request.dataset_dir
        args.labeler_name = request.labeler_name
        args.local_crops_path = request.local_crops_path
        args.predict_ids = request.predict_ids

        run_inference_only(args)
        inference_state = {"status": "completed", "message": "Inference completed successfully."}

    except Exception as e:
        inference_state = {"status": "failed", "message": f"Inference failed: {str(e)}"}


@app.get("/")
def index():
    return "ROI Object Counter - Active Learning Service"


@app.post("/trigger_training/")
async def trigger_training(request: TrainRequest):
    global training_state

    if training_state["status"] == "running":
        return JSONResponse(
            content={"success": False, "message": "Training is already in progress."},
            status_code=status.HTTP_409_CONFLICT,
        )

    thread = threading.Thread(target=_run_training, args=(request,), daemon=True)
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

    thread = threading.Thread(target=_run_inference, args=(request,), daemon=True)
    thread.start()

    return JSONResponse(
        content={"success": True, "message": "Inference started."},
        status_code=status.HTTP_202_ACCEPTED,
    )


@app.get("/inference_status/")
async def get_inference_status():
    return inference_state
