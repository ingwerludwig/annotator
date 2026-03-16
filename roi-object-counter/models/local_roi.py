import os
import cv2
import argparse
import numpy as np
import pandas as pd 
from tqdm import tqdm
from ultralytics import YOLO  # YOLOv8
import matplotlib.pyplot as plt
from pathlib import Path

import copy

from utils.common import load_roi_bboxes, to_cartesian_coords
from utils.common_cv import load_rgb, preview_bboxes, show_image
from utils.frame_proxies import crop_roi, local_to_global_cartesian

class LocalAnnotator:
    '''
    Instead of resizing the entire image, we crop the ROI first then do the resizing afterward.
    Doing so, allow us to have higher effective resolution for each ROI and paint-buckets.

    Important Note:
    - When training this LocalAnnotator models, we need to first apply the "crop_roi" function to convert the frames into crops.
    - All bounding box are stored in the format of class_id, cx, cy, bw, bh; where every information other than the class_id are normalized based on the image dimension.
    '''
    def __init__(self, yolo_ckpt_path):
        self.ref_frame = None
        self.detector = YOLO(yolo_ckpt_path, verbose=False)

    def set_reference_frame(self, frame, local_crops_path):
        self.ref_frame = copy.deepcopy(frame)
        im_height, im_width = self.ref_frame.shape[:2]

        self.local_crop_boxes = load_roi_bboxes(local_crops_path)        
        self.local_crop_boxes = {k: to_cartesian_coords(v, im_width, im_height) for k,v in self.local_crop_boxes.items()}

    def __call__(self, frame, iou_th=0.3):
        if self.ref_frame is None:
            self.set_reference_frame(frame)

        frame_roi, _ = crop_roi(self.local_crop_boxes, frame)
        batch_size = len(frame_roi)

        results = self.detector.predict(frame_roi, batch=batch_size, verbose=False, iou=iou_th)

        # Stack all global bboxes from each area
        detections = []
        for i in range(batch_size):
            bboxes = results[i].boxes.data.cpu().numpy()
            extra_info = bboxes[:, [-2, -1]]  # Conf, class_id
            global_bboxes = local_to_global_cartesian(self.local_crop_boxes[str(i)], bboxes)
            
            if len(global_bboxes) > 0:
                global_bboxes = np.concatenate([global_bboxes, extra_info], axis=1)
                detections.append(global_bboxes)            
        detections = np.concatenate(detections) if detections else np.empty((0, 6))

        return detections, results
    
if __name__ == "__main__":
    from glob import glob
    import numpy as np
    annotator = LocalAnnotator(yolo_ckpt_path="runs/detect/train7/weights/best.pt")

    paths = glob("data/round4_labeling/images/*.png")
    samples = np.random.choice(paths, 10, replace=True)

    for sample in samples:
        frame = load_rgb(sample)
        detections, _ = annotator(frame)

        preview = preview_bboxes(frame, detections, fmt="cartesian")
        show_image(preview)
