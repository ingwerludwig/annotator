import cv2
import matplotlib.pyplot as plt 
from utils.common import to_cartesian_coords

def show_image(image, title="", dpi=300):
    plt.rcParams["figure.dpi"] = dpi

    plt.title(title)
    plt.imshow(image)
    plt.xticks([])
    plt.yticks([])
    plt.show()

def load_rgb(image_path):
    im = cv2.imread(image_path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def save_rgb(filename, im):
    im_rgb = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    return cv2.imwrite(filename, im_rgb)  # Returns True/False depending on success/fail

def preview_bboxes(frame, bboxes, fmt="yolo"):
    im_height, im_width = frame.shape[:2]
    for bbox in bboxes:        
        if fmt == "yolo":
            x1, y1, x2, y2 = map(int, to_cartesian_coords(bbox[1:], im_width, im_height))
        else:
            x1, y1, x2, y2 = map(int, bbox[:4])
        frame = cv2.rectangle(frame, (x1, y1), (x2, y2), color=(255, 255, 0), thickness=2)
    return frame

