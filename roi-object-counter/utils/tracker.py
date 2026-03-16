import cv2
import os
import numpy as np
from glob import glob
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from tqdm import tqdm
import time
import pandas as pd

from utils.common import point_in_rectangle

class ObjectTracker:
    def __init__(self, distance_threshold=50, max_unseen_frames=3):

        self.roi_boxes = {"area-1": [1250, 685, 1555, 835],
                            "area-2": [960, 740, 1195, 875],
                            "area-3": [580, 685, 925, 900],
                            "area-4": [100, 750, 315, 1025],
                            "area-5": [40, 80, 315, 430],}

        self.next_id = 0
        self.tracked_objects = {}  # {id: (x, y, last_seen_frame, unseen_count)} Stores object locations and status
        self.tracked_history = {}  # {id: {start_frame: int, end_frame: int} }
        self.distance_threshold = distance_threshold
        self.max_unseen_frames = max_unseen_frames
        self.current_frame = 0

    def find_roi(self, can_center):
        for roi_name in self.roi_boxes:
            roi_box = self.roi_boxes[roi_name]
            in_roi = point_in_rectangle(roi_box[0], roi_box[1], roi_box[2], roi_box[3], can_center[0], can_center[1])

            # No need to check for other roi boxes, as they are mutually exclusive
            if in_roi: return roi_name
        return None

    def update(self, detections):
        """
        Updates the tracker with new detections in the current frame.

        Args:
            detections: A list of bounding boxes, represented as [x1, y1, x2, y2] coordinates.
        Returns:
            A list of tuples: (object_id, bounding_box)
        """

        self.current_frame += 1  # Increment frame count


        centroids = []
        area_names = []
        for box in detections:
            centroid_x, centroid_y, _, _  = box
            area_name = self.find_roi((centroid_x, centroid_y))
            
            # Don't track anything that's not in the target ROI
            if area_name is None: continue
            
            centroids.append((centroid_x, centroid_y))
            area_names.append(area_name)

        # 1. Handle the First Frame:
        if not self.tracked_objects:
            results = []
            for centroid, box, area_name in zip(centroids, detections, area_names):                
                next_id = "{}_{}".format(self.next_id, area_name)
                self.tracked_objects[next_id] = (centroid, self.current_frame, 0, area_name)  # (centroid, last_seen, unseen_count)
                self.tracked_history[next_id] = {'start_frame': self.current_frame, 'end_frame':  np.nan, "area_name": area_name} #Initialize history. End frame to None
                results.append((next_id, box))
                self.next_id += 1
            return results

        tracked_ids = list(self.tracked_objects.keys())
        if not tracked_ids: # no tracked objects, create new objects
            results = []
            for centroid, box, area_name in zip(centroids, detections, area_names):
                next_id = "{}_{}".format(self.next_id, area_name)
                self.tracked_objects[next_id] = (centroid, self.current_frame, 0, area_name) # (centroid, last_seen, unseen_count)
                self.tracked_history[next_id] = {'start_frame': self.current_frame, 'end_frame':  np.nan, "area_name": area_name}
                results.append((next_id, box))
                self.next_id += 1
            return results


        tracked_centroids = [self.tracked_objects[obj_id][0] for obj_id in tracked_ids] # grab centroid from tuple
        distances = cdist(np.array(tracked_centroids), np.array(centroids))

        assigned_detections = set()
        results = []
        
        for i, tracked_id in enumerate(tracked_ids):
            min_distance_index = np.argmin(distances[i])
            min_distance = distances[i, min_distance_index]
            logged_area = tracked_id.split("_")[1]

            is_same_area = (logged_area == area_names[min_distance_index])
            if (min_distance < self.distance_threshold) and (min_distance_index not in assigned_detections) and is_same_area:
                # Update Tracked object
                self.tracked_objects[tracked_id] = (centroids[min_distance_index], self.current_frame, 0, area_names[min_distance_index])  # Reset unseen_count
                results.append((tracked_id, detections[min_distance_index]))
                assigned_detections.add(min_distance_index)

        # Handle Unassigned Detections (New Objects):
        for i, centroid in enumerate(centroids):
            if i not in assigned_detections:
                next_id = "{}_{}".format(self.next_id, area_names[i])
                self.tracked_objects[next_id] = (centroids[i], self.current_frame, 0, area_names[i]) # (centroid, last_seen, unseen_count)
                self.tracked_history[next_id] = {'start_frame': self.current_frame, 'end_frame': np.nan, "area_name": area_names[i]} # create an empty history
                results.append((next_id, detections[i]))
                self.next_id += 1

        # Handle Lost Tracks:  Crucial step!
        ids_to_remove = []
        for tracked_id in list(self.tracked_objects.keys()): # iterate a copy of the keys
            centroid, last_seen_frame, unseen_count, area_name = self.tracked_objects[tracked_id]
            if self.current_frame - last_seen_frame > 0:
                # Increment unseen count for the objects not seen in current frame.
                unseen_count += 1
                self.tracked_objects[tracked_id] = (centroid, last_seen_frame, unseen_count, area_name) # Update unseen count.

            is_unseen = (self.tracked_objects[tracked_id][2] >= self.max_unseen_frames)
            if is_unseen:
                # Move to history:
                self.tracked_history[tracked_id]['last_area'] = area_name
                self.tracked_history[tracked_id]['end_frame'] = self.current_frame - self.max_unseen_frames # assign end_frame
                ids_to_remove.append(tracked_id) # we want to move this id to history

        for id_to_remove in ids_to_remove:
            del self.tracked_objects[id_to_remove]

        return results
    
