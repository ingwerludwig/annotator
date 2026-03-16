import numpy as np
import cv2
import os 
from typing import List

def find_all(directory: str, extensions: List[str] = None) -> List[str]:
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

def str2bool(v):
  """
  Converts a string to a boolean value.  Recognizes various truthy and falsy strings.

  Args:
    v: The string to convert.

  Returns:
    True if the string represents a truthy value, False otherwise.

  Raises:
    TypeError: If the input is not a string.
  """
  if not isinstance(v, str):
    raise TypeError("Expected a string, got: {}".format(type(v)))

  v = v.lower()
  if v in ('yes', 'true', 't', 'y', '1', 'on'):
    return True
  elif v in ('no', 'false', 'f', 'n', '0', 'off'):
    return False
  else:
    raise ValueError("Invalid boolean string: {}".format(v))

def get_basename(path):
    return os.path.basename(path).rsplit(".", 1)[0]

def load_yolo_bboxes(path):
    bboxes = [x.strip() for x in open(path).readlines()]
    bboxes = np.array([x.split(" ") for x in bboxes]).astype("float32")
    return bboxes

def load_roi_bboxes(path="configs/roi-boxes.txt"):
    '''
    Loads the ROI boxes stored in YOLO coordinate format
    '''

    lines = [line.strip() for line in open(path).readlines()]

    roi_boxes = {}
    for line in lines:
        roi_name, cx, cy, bw, bh = line.split(" ")
        roi_boxes[roi_name] = (float(cx), float(cy), float(bw), float(bh))
    return roi_boxes

def load_roi_bboxes_cartesian(path, im_width, im_height):
    yolo_roi_boxes = load_roi_bboxes(path)
    return {k: to_cartesian_coords(v, im_width, im_height) for k,v in yolo_roi_boxes.items()}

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

def to_yolo_coords(im_width, im_height, bbox):
    x1, y1, x2, y2 = bbox

    width = x2 - x1
    height = y2 - y1
    x_center = (x1 + x2) / 2
    y_center = (y1 + y2) / 2

    x_center_normalized = x_center / im_width
    y_center_normalized = y_center / im_height
    width_normalized = width / im_width
    height_normalized = height / im_height

    return (x_center_normalized, y_center_normalized, width_normalized, height_normalized)

def point_in_rectangle(rect_x1, rect_y1, rect_x2, rect_y2, point_x, point_y):
    if (rect_x1 <= point_x <= rect_x2) and (rect_y1 <= point_y <= rect_y2):
        return True
    else:
        return False

def get_roi_names(detections, roi_boxes):
    '''
    roi_boxes are in cartesian coordinates
    '''

    out_roi_names = []
    for det in detections:
        x1, y1, x2, y2 = det[:4]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        found_roi_name = None
        for roi_name in roi_boxes:
            rect = roi_boxes[roi_name]
            if point_in_rectangle(rect[0], rect[1], rect[2], rect[3], cx, cy):
                found_roi_name = roi_name
                break

        out_roi_names.append(found_roi_name)
    return out_roi_names

if __name__ == "__main__":
    image = cv2.imread("data/reference-frame.png")

    im_height, im_width = image.shape[:2]

    roi_boxes = load_roi_bboxes()
    cartesian_roi_boxes = {k: to_cartesian_coords(v, im_width, im_height) for k,v in roi_boxes.items()}


    for area in cartesian_roi_boxes:
        x1, y1, x2, y2 = cartesian_roi_boxes[area]
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(255, 255, 0), thickness=5)

    import pdb; pdb.set_trace()
    print(roi_boxes)