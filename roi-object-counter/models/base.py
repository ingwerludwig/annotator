import os
import cv2
import argparse
import numpy as np
import pandas as pd 
from tqdm import tqdm
from ultralytics import YOLO  # YOLOv8
import matplotlib.pyplot as plt
from pathlib import Path

class Annotator:
    def __init__(self, yolo_ckpt_path = "runs/detect/train/weights/best.pt",):        
        self.detector = YOLO(yolo_ckpt_path, verbose=False)

    def __call__(self, frame, iou_th=0.3):
        results = self.detector.track(frame, persist=True, verbose=False, iou=iou_th)[0]
        
        detections = results.boxes.data.cpu().numpy()
        return detections, results