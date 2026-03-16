import random
import os
import json
import numpy as np

from utils import find_all_samples, sample_path_to_id

class SimpleScheduler:
    """
    Ensures that all labelers label all images, prioritizes images that are not scheduled.
    """

    def __init__(self, image_data_dir, labeled_data_dir, **kwargs):
        self.image_data_dir = image_data_dir
        self.labeled_data_dir = labeled_data_dir
    
    	# Builds bi-direction adj list for faster query
        self.samples = [sample_path_to_id(x, self.image_data_dir) for x in find_all_samples(self.image_data_dir, [".png", ".jpg"])]
    
    def get_labeled(self, labeler_name):
        root_dir = f"{self.labeled_data_dir}/{labeler_name}"
        sample_ids = [
            sample_path_to_id(x, root_dir)
            for x in find_all_samples(root_dir, [".txt"])
            if os.path.getsize(x) > 0
        ]
        return sample_ids
    
    def generate_pool(self, labeler_name):
        sample_ids = self.get_labeled(labeler_name)
        unlabeled = [x for x in self.samples if x not in sample_ids]
        return unlabeled

    def get_count(self, labeler_name):
        sample_ids = self.get_labeled(labeler_name)
        return len(sample_ids)
    
    def generate(self, labeler_name, batch_size):
        '''
        Check if labeler name exists, otherwise register the labeler.
        Returns a list of sample_ids with the size of batch_size, specific for labeler_name
        '''
        pool = self.generate_pool(labeler_name)
        if len(pool) == 0: return None
        if len(pool) < batch_size: return pool
        return np.random.choice(pool, batch_size, replace=False)

    def generate_labeled_pool(self, labeler_name):
        """Returns labeled sample_ids sorted by file modification time (oldest first)."""
        root_dir = f"{self.labeled_data_dir}/{labeler_name}"
        label_paths = [
            p for p in find_all_samples(root_dir, [".txt"])
            if os.path.getsize(p) > 0
        ]
        # Sort by modification time (oldest first) so you review earliest work first
        label_paths.sort(key=lambda p: os.path.getmtime(p))
        sample_ids = [sample_path_to_id(x, root_dir) for x in label_paths]
        return sample_ids

    def generate_review(self, labeler_name, batch_size, offset=0):
        """Returns a batch of already-labeled sample_ids for review, with pagination."""
        pool = self.generate_labeled_pool(labeler_name)
        if offset >= len(pool):
            return None, len(pool)
        batch = pool[offset:offset + batch_size]
        if len(batch) == 0:
            return None, len(pool)
        return batch, len(pool)
