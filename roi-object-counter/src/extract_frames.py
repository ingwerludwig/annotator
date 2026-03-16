import cv2
import os
import argparse 
from pathlib import Path
import random 
import numpy as np 
from tqdm import tqdm
from utils.common import get_basename

def extract_frames(args):    
    video_path = args.in_video
    output_folder = args.out_folder

    Path(output_folder).mkdir(exist_ok=True, parents=True)

    # Open the video file
    video_capture = cv2.VideoCapture(video_path)

    if not video_capture.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)  # Frames per second (for informational purposes)

    print(f"Total frames: {frame_count}")
    print(f"Frames per second: {fps}")
    
    frame_number = 0
    success = True
    
    # Set random seed
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    pbar = tqdm(total=frame_count, desc="Extracting Frames", unit=" frames", postfix=f"Total {frame_count} frames")

    while success:
        success, frame = video_capture.read()  # Read a frame
        if not success: break

        val = np.random.rand()

        if val > args.frame_dropout_prob:

            out_frame = cv2.resize(frame, None, fx=args.image_scale, fy=args.image_scale)
            sample_id = "{}__frame{:0>8d}.{}".format(get_basename(video_path), frame_number, args.out_image_ext)
            cv2.imwrite(f"{output_folder}/{sample_id}", out_frame)  

        frame_number += 1
        pbar.update(1)

    # Release the video capture object
    video_capture.release()

    print("Frame extraction complete.")


# Example usage:
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_video", required=True)
    parser.add_argument("--out_folder", required=True)

    parser.add_argument("--out_image_ext", default="jpg", choices=["jpg", "png"], help="Extracted frame extension, uses JPEG for storage efficiency")
    parser.add_argument("--random_seed", type=int, default=100)

    # Proxies
    parser.add_argument("--frame_dropout_prob", type=float, default=0, help="Probability to drop a frame")
    parser.add_argument("--image_scale", type=float, default=1.0, help="Reduce the resolution of extracted frames")

    args = parser.parse_args()
    extract_frames(args)
