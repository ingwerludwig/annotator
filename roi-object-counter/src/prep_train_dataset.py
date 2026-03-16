'''
This script requires frame-level labels to be available
'''
import argparse

import os
from glob import glob
from pathlib import Path

from tqdm import tqdm

from utils.common import *
from utils.common_cv import *
from utils.frame_proxies import crop_roi

def main(args):    
    local_crop_boxes = None

    # Verify if the current runtime is viable
    in_image_dir = args.in_image_folder
    in_label_dir = args.in_bbox_folder
    assert os.path.exists(in_image_dir) 
    assert os.path.exists(in_label_dir) 

    print("Successfully verified prequisite folders")

    out_image_dir = f"{args.out_folder}/images/"
    out_label_dir = f"{args.out_folder}/labels/"

    Path(out_image_dir).mkdir(parents=True, exist_ok=True)
    Path(out_label_dir).mkdir(parents=True, exist_ok=True)

    frame_ids = [get_basename(x) for x in glob(in_label_dir + "/*.txt")]

    for frame_id in tqdm(frame_ids):
        image_path = f"{in_image_dir}/{frame_id}.png"
        bbox_path = f"{in_label_dir}/{frame_id}.txt"
        
        is_valid = os.path.exists(image_path) & os.path.exists(bbox_path)
        if is_valid == False: continue


        frame = load_rgb(image_path)
        im_height, im_width = frame.shape[:2]
        if local_crop_boxes is None:
            local_crop_boxes = load_roi_bboxes(args.local_crops_path)
            local_crop_boxes = {k: to_cartesian_coords(v, im_width, im_height) for k,v in local_crop_boxes.items()}
        
        yolo_bboxes = load_yolo_bboxes(bbox_path)
        frame_roi, bbox_roi = crop_roi(local_crop_boxes, frame, yolo_bboxes)

        N = len(local_crop_boxes)

        for i in range(N):
            region_id = "{:0>2d}".format(i)
            if len(bbox_roi[i]) > 0:
                out_image_path = f"{out_image_dir}/{frame_id}_{region_id}.png"
                out_label_path = f"{out_label_dir}/{frame_id}_{region_id}.txt"
                save_rgb(out_image_path, frame_roi[i])


                annotation_txt = ""
                
                for bbox in bbox_roi[i]:
                    try:
                        
                        yolo_coords = ["{:.4f}".format(x) for x in bbox[1:]]
                        annotation_txt += "{} {}\n".format(bbox[0], " ".join(yolo_coords))
                    except ValueError as e:
                        print("Unable to process detection", bbox)
                        continue

                with open(out_label_path, "w") as f:
                    f.write(annotation_txt)
            
            # preview = preview_bboxes(frame_roi[i], bbox_roi[i])
            # show_image(preview)

if __name__ == '__main__':

    '''
    This script will create properly cropped ROIs
    - <out_folder>/images        # Cropped version 
    - <out_folder>/labels        # BBoxes of the cropped version
    
    We purposely separate the in_image_folder and in_bbox_folder to allow for easier dataset creation when trying to compare multiple label sources.
    It's also usable to experiment for experimenting on image sizes obtained from "extract_frames.py"
    The images and labels are matched through sample_ids obtained by utils.common.get_basename
    
    Example usage:
        python -m src.prep_frame_dataset --in_image_folder=... --in_bbox_folder=... --out_folder=...
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_crops_path", default="configs/local-crops.txt", help="The text file defining the crop areas") 

    parser.add_argument("--in_image_folder", required=True, help="The root folder containing all images") 
    parser.add_argument("--in_bbox_folder", required=True, help="The root folder containing all bbox labels") 

    parser.add_argument("--out_folder", required=True, help="Location to store the local cropped areas")

    args = parser.parse_args()

    main(args)

