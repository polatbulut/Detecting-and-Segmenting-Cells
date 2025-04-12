import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi


def detect_boundaries(image):
    """
    Detect white boundaries in the RGB image.
    Assumes white has high values in all channels.
    """
    lower_white = np.array([240, 240, 240], dtype=np.uint8)
    upper_white = np.array([255, 255, 255], dtype=np.uint8)
    boundary_mask = cv2.inRange(image, lower_white, upper_white)
    boundary_mask = (boundary_mask // 255).astype(np.uint8)
    return boundary_mask


def compute_modified_distance_transform(image, foreground_mask):
    """
    Compute a distance transform based on the distance from each foreground pixel
    to the nearest white boundary.
    """
    boundary_mask = detect_boundaries(image)
    # Invert the boundary mask (so that boundaries are 0 and others 1)
    non_boundary = 1 - boundary_mask  
    dt_mask = non_boundary * foreground_mask  # Only compute in foreground
    dt = cv2.distanceTransform(dt_mask.astype(np.uint8), cv2.DIST_L2, 5)
    return dt


def find_cell_locations(image, foreground_mask, min_dt_value=5, display=False):
    """
    Find cell locations by computing a modified distance transform and extracting
    regional maxima. Returns a list of (x, y) coordinates.
    """
    dt = compute_modified_distance_transform(image, foreground_mask)
    # Smooth the DT to suppress noise:
    dt_smoothed = cv2.GaussianBlur(dt, (5, 5), 0)
    # Use a local maximum filter for regional maxima:
    neighborhood_size = 3
    local_max = ndi.maximum_filter(dt_smoothed, size=neighborhood_size) == dt_smoothed
    # Consider only foreground pixels:
    local_max = local_max & (foreground_mask.astype(bool))
    # Threshold the regional maxima (only consider strong peaks)
    local_max = local_max & (dt_smoothed >= min_dt_value)
    
    # Get coordinates (ndarray: [row, col])
    coords = np.argwhere(local_max)
    # Convert coordinates to list of (x, y)
    cell_locations = [(int(pt[1]), int(pt[0])) for pt in coords]
    
    if display:
        plt.figure(figsize=(6,6))
        plt.imshow(image[..., ::-1])
        plt.title('Detected Cell Centers')
        for (x, y) in cell_locations:
            plt.plot(x, y, 'ro')
        plt.show()
        
        plt.figure()
        plt.title('Smoothed Distance Transform')
        plt.imshow(dt_smoothed, cmap='jet')
        plt.colorbar()
        plt.show()
        
    return cell_locations, dt_smoothed


def compute_cell_detection_metrics(cell_locations, gold_cells):
    """
    Evaluate cell detection:
    - For each detected center, check if it falls within a gold cell (gold_cells > 0).
    - A gold cell is a true positive if exactly one center is found in it.
    Returns precision, recall and F-score.
    """
    gold_cell_ids = np.unique(gold_cells)
    gold_cell_ids = gold_cell_ids[gold_cell_ids != 0]
    detection_counts = {cell_id: 0 for cell_id in gold_cell_ids}
    false_positives = 0
    
    for (x, y) in cell_locations:
        label = gold_cells[y, x]
        if label != 0:
            detection_counts[label] += 1
        else:
            false_positives += 1
            
    true_positives = sum(1 for count in detection_counts.values() if count == 1)
    false_negatives = len(gold_cell_ids) - true_positives
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    fscore = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, fscore
