from pydantic import BaseModel
from typing import Dict, List, Tuple

# Represents the raw bounding box data from the API: [classId, cx, cy, width, height]
ApiBoundingBoxTuple = Tuple[str, float, float, float, float]

class ApiImagePayload(BaseModel):
    image_id: str
    image_url: str
    image_width: int
    image_height: int
    classes: Dict[str, str] = {}
    default_bbox: List[ApiBoundingBoxTuple] = []
    labeler_bbox: List[ApiBoundingBoxTuple] = []
    labeler_annotated: bool = False  # True if labeler has a label file (even if empty)

class ImageIdRequest(BaseModel):
    image_id: str
    labeler_name: str

class BatchRequest(BaseModel):
    labeler_name: str
    batch_size: int


# Save Annotations
class BoundingBoxAnnotation(BaseModel):
  id: int
  label: str
  x1: float
  y1: float
  x2: float
  y2: float

class ImageAnnotation(BaseModel):
    id: str
    url: str
    boxes: List[BoundingBoxAnnotation]

class SaveAnnotationRequest(BaseModel):
    labeler_name: str
    annotations: List[ImageAnnotation]

class ReviewBatchRequest(BaseModel):
    labeler_name: str
    batch_size: int
    offset: int = 0

class TrainRequest(BaseModel):
    labeler_name: str
    pretrained_weights: str = ""  # Empty string means use config default
    epochs: int = 0  # 0 means use config default
    predict_ids: List[str] = []  # If set, inference runs only on these image IDs

class ExportCOCORequest(BaseModel):
    labeler_name: str

class InferenceRequest(BaseModel):
    labeler_name: str
    predict_ids: List[str] = []  # Empty = all remaining unlabeled

class PeekBatchRequest(BaseModel):
    labeler_name: str
    batch_size: int

class BatchAtOffsetRequest(BaseModel):
    labeler_name: str
    batch_size: int
    offset: int = 0