import cv2
import numpy as np
import matplotlib.pyplot as plt


def obtain_foreground_mask(image_path, display=False):
    """
    Reads an RGB image, converts it to grayscale, applies Gaussian smoothing,
    Otsu thresholding, and morphological operations to produce a binary mask.
    Returns the binary mask (0 and 1) and the original image.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise IOError(f'Image at {image_path} not found.')
    # Convert to grayscale:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian blur:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Apply Otsu thresholding:
    ret, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Normalize mask to 0 and 1:
    mask = (thresh // 255).astype(np.uint8)
    # Apply morphological operations:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_clean = cv2.morphologyEx(mask_open, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    if display:
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.title('Grayscale Image')
        plt.imshow(gray, cmap='gray')
        plt.subplot(1, 2, 2)
        plt.title('Estimated Foreground Mask')
        plt.imshow(mask_clean, cmap='gray')
        plt.show()
        
    return mask_clean, image


def compute_pixel_metrics(pred_mask, gold_mask):
    """
    Compute pixel-wise precision, recall and F1-score.
    Both masks should be binary (0 for background and 1 for foreground).
    """
    pred = pred_mask.astype(bool)
    gold = gold_mask.astype(bool)
    tp = np.sum(pred & gold)
    fp = np.sum(pred & ~gold)
    fn = np.sum(~pred & gold)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    fscore = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, fscore
