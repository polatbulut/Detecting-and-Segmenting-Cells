import cv2
import numpy as np
import matplotlib.pyplot as plt


def region_growing(image, foreground_mask, seeds, intensity_threshold=20, display=False):
    """
    Apply region growing segmentation starting from the provided seed points.
    Uses grayscale intensity similarity to determine membership.
    Returns a segmentation map with unique labels for each region (background=0).
    """
    # Convert the image to grayscale.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    segmentation = np.zeros(foreground_mask.shape, dtype=np.int32)
    visited = np.zeros(foreground_mask.shape, dtype=bool)
    
    region_id = 1
    for seed in seeds:
        x, y = seed
        # Skip if the seed is not in the foreground or already assigned.
        if foreground_mask[y, x] == 0 or segmentation[y, x] != 0:
            continue
        
        seed_intensity = gray[y, x]
        segmentation[y, x] = region_id
        queue = [(x, y)]
        visited[y, x] = True
        
        while queue:
            cx, cy = queue.pop(0)
            # Check 8-connected neighbors:
            for nx in range(cx - 1, cx + 2):
                for ny in range(cy - 1, cy + 2):
                    if nx < 0 or ny < 0 or nx >= segmentation.shape[1] or ny >= segmentation.shape[0]:
                        continue
                    if visited[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    if foreground_mask[ny, nx] == 0:
                        continue
                    if abs(int(gray[ny, nx]) - int(seed_intensity)) <= intensity_threshold:
                        segmentation[ny, nx] = region_id
                        queue.append((nx, ny))
        region_id += 1

    if display:
        plt.figure(figsize=(6, 6))
        plt.title('Region Growing Segmentation')
        plt.imshow(segmentation, cmap='nipy_spectral')
        plt.colorbar()
        plt.show()
        
    return segmentation

def compute_segmentation_threshold_metrics(segmentation, gold_segmentation, thresholds=[0.5, 0.75, 0.9]):
    """
    For each estimated region, compute the best matching Dice and IoU scores against all gold cells.
    Then, for each threshold, compute the fraction of estimated regions whose best scores exceed that threshold.
    Returns a dictionary mapping metric@threshold to the proportion.
    """
    gold_labels = np.unique(gold_segmentation)
    gold_labels = gold_labels[gold_labels != 0]
    est_labels = np.unique(segmentation)
    est_labels = est_labels[est_labels != 0]
    
    dice_scores = []
    iou_scores = []
    
    for label in est_labels:
        est_mask = segmentation == label
        best_dice = 0
        best_iou = 0
        for gold in gold_labels:
            gold_mask = gold_segmentation == gold
            intersection = np.sum(est_mask & gold_mask)
            if intersection == 0:
                continue
            est_area = np.sum(est_mask)
            gold_area = np.sum(gold_mask)
            dice = (2 * intersection) / (est_area + gold_area)
            union = est_area + gold_area - intersection
            iou = intersection / union
            best_dice = max(best_dice, dice)
            best_iou = max(best_iou, iou)
        dice_scores.append(best_dice)
        iou_scores.append(best_iou)
    
    results = {}
    for t in thresholds:
        dice_count = sum(1 for d in dice_scores if d >= t)
        iou_count = sum(1 for i in iou_scores if i >= t)
        results[f'Dice@{t}'] = dice_count / len(est_labels) if len(est_labels) > 0 else 0
        results[f'IoU@{t}'] = iou_count / len(est_labels) if len(est_labels) > 0 else 0
    return results
