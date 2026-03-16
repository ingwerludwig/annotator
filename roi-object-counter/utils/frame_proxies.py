import cv2
import numpy as np
from utils.common import load_roi_bboxes, to_cartesian_coords, load_yolo_bboxes
from utils.common_cv import load_rgb, show_image, preview_bboxes

def crop_roi(roi_boxes, input_frame, input_yolo_bbox=None):
    """
    Crops regions of interest (ROIs) from an image and transforms the YOLO bounding boxes to the local coordinate system of each crop.

    Args:
        roi_boxes (list): A list of ROI bounding boxes, where each ROI is a tuple (x1, y1, x2, y2) representing the top-left and bottom-right coordinates of the ROI. These are in the global coordinate system.
        input_frame (np.ndarray): The input image frame (height, width, channels).
        input_yolo_bbox (list, optional): A list of YOLO bounding boxes in the format (class_id, center_x, center_y, width, height), where coordinates are normalized (0 to 1) relative to the input_frame's dimensions. Defaults to None.

    Returns:
        tuple: A tuple containing:
            - cropped_frames (list): A list of cropped image frames corresponding to the ROIs.
            - local_yolo_bbox (list, optional): A list of lists.  Each inner list contains YOLO bounding boxes that fall within the corresponding ROI. Bounding boxes are transformed to the local coordinate system of the cropped frame.  Returned only if `input_yolo_bbox` is provided.
    """

    cropped_frames = []
    local_yolo_bbox = [] if input_yolo_bbox is not None else None

    height, width = input_frame.shape[:2]

    for roi_box in roi_boxes.values():
        x1, y1, x2, y2 = map(int, roi_box)  # Ensure ROI coordinates are integers

        # Clip ROI to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        cropped_frame = input_frame[y1:y2, x1:x2]
        cropped_frames.append(cropped_frame)

        if input_yolo_bbox is not None:
            roi_local_bboxes = []
            for class_id, center_x, center_y, bbox_width, bbox_height in input_yolo_bbox:
                # Convert YOLO normalized coordinates to absolute coordinates
                x_center_abs = center_x * width
                y_center_abs = center_y * height
                bbox_width_abs = bbox_width * width
                bbox_height_abs = bbox_height * height

                # Check if the bounding box center falls within the ROI
                if x1 <= x_center_abs <= x2 and y1 <= y_center_abs <= y2:
                    # Transform YOLO coordinates to the local coordinate system
                    local_center_x = (x_center_abs - x1) / (x2 - x1)  # Normalize by ROI width
                    local_center_y = (y_center_abs - y1) / (y2 - y1)  # Normalize by ROI height
                    local_width = bbox_width_abs / (x2 - x1)  # Normalize by ROI width
                    local_height = bbox_height_abs / (y2 - y1)  # Normalize by ROI height

                    roi_local_bboxes.append([class_id, local_center_x, local_center_y, local_width, local_height])

            local_yolo_bbox.append(roi_local_bboxes)

    if input_yolo_bbox is not None:
        return cropped_frames, local_yolo_bbox
    else:
        return cropped_frames, None

def local_to_global_cartesian(roi_box_singleton, local_bboxes):    
    anchor_x1, anchor_y1, anchor_x2, anchor_y2 = map(int, roi_box_singleton)

    global_bboxes = []
    for local_bbox in local_bboxes:
        x1, y1, x2, y2 = map(int, local_bbox[:4])

        global_bbox = (x1 + anchor_x1, y1 + anchor_y1, x2 + anchor_x1, y2 + anchor_y1)
        global_bboxes.append(global_bbox)
        
    if len(global_bboxes) > 0:
        return np.stack(global_bboxes)
    return np.array([])


def local_to_global_yolo(roi_box_singleton, yolo_bbox, image_width, image_height):
    """
    Transforms YOLO bounding boxes from the local coordinate system of an ROI back to the global coordinate system of the original image.

    Args:
        roi_box_singleton (tuple): The ROI bounding box (x1, y1, x2, y2) in the global coordinate system.
        yolo_bbox (list): A list of YOLO bounding boxes in the format (class_id, center_x, center_y, width, height), where coordinates are normalized (0 to 1) relative to the cropped ROI's dimensions.
        image_width (int): The width of the original image.
        image_height (int): The height of the original image.

    Returns:
        list: A list of YOLO bounding boxes in the global coordinate system, in the format (class_id, center_x, center_y, width, height).
    """

    x1, y1, x2, y2 = map(int, roi_box_singleton)
    global_yolo_bbox = []

    for class_id, center_x, center_y, bbox_width, bbox_height in yolo_bbox:
        # Convert local YOLO coordinates to absolute coordinates within the ROI
        x_center_local_abs = center_x * (x2 - x1)
        y_center_local_abs = center_y * (y2 - y1)
        bbox_width_local_abs = bbox_width * (x2 - x1)
        bbox_height_local_abs = bbox_height * (y2 - y1)

        # Transform to global coordinates
        x_center_global_abs = x_center_local_abs + x1
        y_center_global_abs = y_center_local_abs + y1

        # Normalize by the original image dimensions
        center_x_global = x_center_global_abs / image_width
        center_y_global = y_center_global_abs / image_height
        width_global = bbox_width_local_abs / image_width
        height_global = bbox_height_local_abs / image_height

        global_yolo_bbox.append([class_id, center_x_global, center_y_global, width_global, height_global])

    return global_yolo_bbox


if __name__ == '__main__':
    local_crop_boxes = "data/local-crops.txt"
    frame_path = "data/round4_labeling/images/frame_0005.png"
    bbox_path = "data/round4_labeling/labels/frame_0005.txt"

    frame = load_rgb(frame_path)
    im_height, im_width = frame.shape[:2]

    local_crop_boxes = load_roi_bboxes(local_crop_boxes)
    local_crop_boxes = {k: to_cartesian_coords(v, im_width, im_height) for k,v in local_crop_boxes.items()}

    yolo_bboxes = load_yolo_bboxes(bbox_path)
    frame_roi, bbox_roi = crop_roi(local_crop_boxes, frame, yolo_bboxes)

    N = len(local_crop_boxes)

    for i in range(N):
        preview = preview_bboxes(frame_roi[i], bbox_roi[i])
        show_image(preview)