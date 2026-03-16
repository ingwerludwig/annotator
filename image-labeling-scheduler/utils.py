import os
import yaml
import cv2
from typing import List

def sample_path_to_id(sample_path, root_dir=""):
    # Remove root_directory
    if root_dir != "": 
        sample_path = sample_path.replace(root_dir, "")

    # Remove leading "/" 
    if sample_path.startswith("/"):
        sample_path = sample_path[1:]
    # Remove extension (split on last dot only, to handle filenames with dots)
    if "." in sample_path:
        return sample_path.rsplit(".", 1)[0]

    return sample_path

def find_all_samples(directory: str, extensions: List[str] = None) -> List[str]:
    """
    Recursively finds all files with specified extensions under a given directory.

    Args:
        directory: The root directory to search in.
        extensions: A list of file extensions to filter for (e.g., ['.txt', '.csv']).
                    If None, all files are returned.

    Returns:
        A list of absolute paths to the files found.  Returns an empty list if no files are found.
    """

    sample_paths: List[str] = []

    for root, _, files in os.walk(directory):
        for file in files:
            if extensions is None or any(file.endswith(ext) for ext in extensions):
                absolute_path = os.path.join(root, file)
                absolute_path = absolute_path.replace("\\","/").replace("//","/")
                sample_paths.append(absolute_path)

    return sample_paths

def to_cartesian_coords(yolo_bbox, im_width, im_height): 
    cx, cy, w, h = yolo_bbox

    w = w * im_width
    h = h * im_height

    cx = cx * im_width
    cy = cy * im_height

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = x1 + w
    y2 = y1 + h

    return int(x1), int(y1), int(x2), int(y2)

def to_yolo_coords(cartesian_bbox, im_width, im_height):
    ''' 
    Converts cartesian coordinates into YOLO format
    '''
    x1, y1, x2, y2 = cartesian_bbox

    width = x2 - x1
    height = y2 - y1
    x_center = (x1 + x2) / 2
    y_center = (y1 + y2) / 2

    x_center_normalized = x_center / im_width
    y_center_normalized = y_center / im_height
    width_normalized = width / im_width
    height_normalized = height / im_height

    return (x_center_normalized, y_center_normalized, width_normalized, height_normalized)

def load_bbox(bbox_path, im_width, im_height):
    if os.path.exists(bbox_path) == False: return [] 
    
    # Returns a list from the given file
    lines = [x.strip() for x in open(bbox_path).readlines()]

    bbox_data = []
    for line in lines:
        data = line.split(" ")
        cx, cy, w, h = float(data[1]), float(data[2]), float(data[3]), float(data[4])
        x1, y1, x2, y2 = to_cartesian_coords((cx, cy, w, h), im_width, im_height)
    
        data = (str(data[0]), x1/im_width, y1/im_height, x2/im_width, y2/im_height)
        bbox_data.append(data)
    return bbox_data

def get_image_dimension(sample_id, image_dir):
    
    image_path = f"{image_dir}/{sample_id}.png"
    if os.path.exists(image_path) == False:
        image_path = f"{image_dir}/{sample_id}.jpg"
        if os.path.exists(image_path) == False:
            return None
        
    image = cv2.imread(image_path)
    im_height, im_width = image.shape[:2]
    return im_width, im_height

def load_sample(sample_id, labeler_name, dataset_dir, image_dir, labels_dir):
    payload_data = {}

    # 1. Verify if the ImageID exists
    image_path = f"{image_dir}/{sample_id}.png"
    ext = "png"
    if os.path.exists(image_path) == False:
        image_path = f"{image_dir}/{sample_id}.jpg"
        ext = "jpg"
        if os.path.exists(image_path) == False:
            return None
        
    image = cv2.imread(image_path)
    im_height, im_width = image.shape[:2]

    image_url = f"/static/images/{sample_id}.{ext}"  # Assuming static file serving.
    payload_data["image_id"] = sample_id
    payload_data["image_url"]= image_url
    payload_data["image_width"] = im_width
    payload_data["image_height"] = im_height
    
    # 2. Load classes specific towards the dataset from dataset/named_labels.yaml
    class_names = yaml.safe_load(open(f"{dataset_dir}/named_labels.yaml", "r"))

    # 3. Load default bbox labels, if available
    bbox_path = f"{labels_dir}/default/{sample_id}.txt"
    payload_data["default_bbox"] = load_bbox(bbox_path, im_width=im_width, im_height=im_height)

    # 4. Load labeler's bbox labels, if available
    bbox_path = f"{labels_dir}/{labeler_name}/{sample_id}.txt"
    payload_data["labeler_bbox"] = load_bbox(bbox_path, im_width=im_width, im_height=im_height)
    payload_data["labeler_annotated"] = os.path.exists(bbox_path)

    # 5. Load the class labels associated to the dataset
    payload_data["classes"] = class_names
    
    return payload_data

