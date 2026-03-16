import argparse 
from pathlib import Path
import cv2
import os
from tqdm import tqdm
import random

from glob import glob
from models.local_roi import LocalAnnotator
from utils.common import to_yolo_coords, find_all, get_basename

from tqdm import tqdm

def get_bboxes(args):
    # Initialize annotator
    annotator = LocalAnnotator(yolo_ckpt_path=args.ckpt_path)

    # Get list of frames, optionally skipping already-labeled images
    image_paths = find_all(args.in_folder, [".png", ".jpg"])
    skip_ids = getattr(args, "skip_ids", None)
    if skip_ids:
        image_paths = [p for p in image_paths if get_basename(p) not in skip_ids]
    print("Found {} images to predict on".format(len(image_paths)))
    
    # Prepare output folder
    Path(args.out_folder).mkdir(exist_ok=True, parents=True)

    for image_path in tqdm(image_paths):
        frame = cv2.imread(image_path)

        annotator.set_reference_frame(frame, args.local_crops_path)
        # Iniitalize frame size
        im_height, im_width = frame.shape[:2]
        detections,  _ = annotator(frame)  # Process the frame
        annotation_txt = ""

        for det in detections:
            try:
                x1, y1, x2, y2 = det[:4]                
                class_id = int(det[-1])
                
                yolo_coords = to_yolo_coords(im_width, im_height, (x1, y1, x2, y2))
                yolo_coords = ["{:.4f}".format(x) for x in yolo_coords]
                annotation_txt += "{} {}\n".format(class_id, " ".join(yolo_coords))

            except ValueError as e:
                print("Unable to process detection", det, "reason", e)
                continue

        sample_id = get_basename(image_path)
        annotation_path = "{}/{}.txt".format(args.out_folder, sample_id)
        
        with open(annotation_path, "w") as f: 
            f.write(annotation_txt)


if __name__ == "__main__":
    '''
    python -m src.inference --in_folder=/dataset/har_labeling/images/ --out_folder=/dataset/har_labeling/labels/default/ --ckpt_path=weights/bucket_ft_yolo8m.pt
    
    '''
    parser = argparse.ArgumentParser()

    parser.add_argument("--in_folder", required=True)
    parser.add_argument("--ckpt_path", required=True)  
    parser.add_argument("--out_folder", required=True)

    parser.add_argument("--local_crops_path", default="configs/local-crops.txt")  

    args = parser.parse_args()

    get_bboxes(args)
