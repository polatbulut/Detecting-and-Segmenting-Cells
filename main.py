from part1 import obtain_foreground_mask, compute_pixel_metrics
from part2 import find_cell_locations, compute_cell_detection_metrics
from part3 import region_growing, compute_segmentation_threshold_metrics
import numpy as np
import matplotlib.pyplot as plt


def load_gold_mask(txt_path):
    return np.loadtxt(txt_path, dtype=np.uint8)


def load_gold_cells(txt_path):
    return np.loadtxt(txt_path, dtype=np.uint8)


def main():
    image_files = ["data/im1.jpg", "data/im2.jpg", "data/im3.jpg"]
    gold_mask_files = ["data/im1_gold_mask.txt", "data/im2_gold_mask.txt", "data/im3_gold_mask.txt"]
    gold_cell_files = ["data/im1_gold_cells.txt", "data/im2_gold_cells.txt", "data/im3_gold_cells.txt"]

    part1_metrics = []
    part2_metrics = []
    part3_metrics_all = []

    for i in range(len(image_files)):
        print(f"Processing {image_files[i]} ...")
        # Obtain Foreground Mask
        mask_est, image = obtain_foreground_mask(image_files[i])
        gold_mask = load_gold_mask(gold_mask_files[i])
        p, r, f1 = compute_pixel_metrics(mask_est, gold_mask)
        part1_metrics.append((p, r, f1))
        print(f"Part 1 - Pixel-level Metrics: Precision={p:.3f}, Recall={r:.3f}, F-score={f1:.3f}")

        plt.figure()
        plt.title(f"Part 1: Estimated Foreground Mask (Image {i+1})")
        plt.imshow(mask_est, cmap="gray")
        plt.savefig(f"output/part1_mask_im{i+1}.jpg")
        plt.close()

        # Detect Cell Locations
        cell_locations, dt_smoothed = find_cell_locations(image, mask_est)
        gold_cells = load_gold_cells(gold_cell_files[i])
        p2, r2, f1_2 = compute_cell_detection_metrics(cell_locations, gold_cells)
        part2_metrics.append((p2, r2, f1_2))
        print(f"Part 2 - Cell Detection Metrics: Precision={p2:.3f}, Recall={r2:.3f}, F-score={f1_2:.3f}")

        plt.figure()
        plt.imshow(image[..., ::-1])
        for (x, y) in cell_locations:
            plt.plot(x, y, "ro", markersize=4)
        plt.title(f"Part 2: Detected Cell Locations (Image {i+1})")
        plt.savefig(f"output/part2_cell_locations_im{i+1}.jpg")
        plt.close()

        # Region Growing Segmentation
        segmentation = region_growing(image, mask_est, cell_locations)
        seg_results = compute_segmentation_threshold_metrics(segmentation, gold_cells)
        part3_metrics_all.append(seg_results)
        print("Part 3 - Segmentation Metrics:")
        for key, value in seg_results.items():
            print(f"   {key}: {value:.3f}")

        
        plt.figure()
        plt.title(f"Part 3: Region Growing Segmentation (Image {i+1})")
        plt.imshow(segmentation, cmap="nipy_spectral")
        plt.colorbar()
        plt.savefig(f"output/part3_segmentation_im{i+1}.jpg")
        plt.close()

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.title("Estimated Foreground Mask")
        plt.imshow(mask_est, cmap="gray")
        plt.subplot(1, 3, 2)
        plt.title("Cell Locations")
        plt.imshow(image[..., ::-1])
        for (x, y) in cell_locations:
            plt.plot(x, y, "ro", markersize=4)
        plt.subplot(1, 3, 3)
        plt.title("Region Growing Segmentation")
        plt.imshow(segmentation, cmap="nipy_spectral")
        plt.tight_layout()
        plt.savefig(f"output/visual_results_im{i+1}.png")
        plt.show()

    # Print summary metrics:
    print("\nPart 1:\n")
    for idx, (p, r, f) in enumerate(part1_metrics):
        print(f"  {image_files[idx]}: Precision={p:.3f}, Recall={r:.3f}, F-score={f:.3f}")

    print("\nPart 2:\n")
    for idx, (p, r, f) in enumerate(part2_metrics):
        print(f"  {image_files[idx]}: Precision={p:.3f}, Recall={r:.3f}, F-score={f:.3f}")

    print("\nPart 3:\n")
    for idx, metrics in enumerate(part3_metrics_all):
        print(f"  {image_files[idx]}:")
        for key, value in metrics.items():
            print(f"    {key}: {value:.3f}")


if __name__ == '__main__':
    main()
