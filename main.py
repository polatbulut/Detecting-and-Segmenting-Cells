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

    part1_results = []
    part2_results = []
    part3_results = []

    for i in range(len(image_files)):
        print(f"Processing {image_files[i]} ...")
        # Obtain Foreground Mask
        mask_est, image = obtain_foreground_mask(image_files[i])
        gold_mask = load_gold_mask(gold_mask_files[i])
        p, r, f1 = compute_pixel_metrics(mask_est, gold_mask)
        part1_metrics.append((p, r, f1))
        print(f"Part 1 - Pixel-level Metrics: Precision={p:.3f}, Recall={r:.3f}, F-score={f1:.3f}")
        part1_results.append(mask_est)

        plt.figure()
        plt.title(f"Part 1: Estimated Foreground Mask (Image {i+1})")
        plt.imshow(mask_est, cmap="gray")
        plt.savefig(f"output/part1/mask_im{i+1}.jpg")
        plt.close()

        # Detect Cell Locations
        cell_locations, dt_smoothed = find_cell_locations(image, mask_est)
        gold_cells = load_gold_cells(gold_cell_files[i])
        p2, r2, f1_2 = compute_cell_detection_metrics(cell_locations, gold_cells)
        part2_metrics.append((p2, r2, f1_2))
        print(f"Part 2 - Cell Detection Metrics: Precision={p2:.3f}, Recall={r2:.3f}, F-score={f1_2:.3f}")
        image_rgb = image[..., ::-1]
        part2_results.append((image_rgb, cell_locations))

        plt.figure()
        plt.imshow(image[..., ::-1])
        for (x, y) in cell_locations:
            plt.plot(x, y, "ro", markersize=4)
        plt.title(f"Part 2: Detected Cell Locations (Image {i+1})")
        plt.savefig(f"output/part2/cell_locations_im{i+1}.jpg")
        plt.close()

        # Region Growing Segmentation
        segmentation = region_growing(image, mask_est, cell_locations)
        seg_results = compute_segmentation_threshold_metrics(segmentation, gold_cells)
        part3_metrics_all.append(seg_results)
        print("Part 3 - Segmentation Metrics:")
        for key, value in seg_results.items():
            print(f"   {key}: {value:.3f}")
        part3_results.append(segmentation)

        plt.figure()
        plt.title(f"Part 3: Region Growing Segmentation (Image {i+1})")
        plt.imshow(segmentation, cmap="nipy_spectral")
        plt.colorbar()
        plt.savefig(f"output/part3/segmentation_im{i+1}.jpg")
        plt.close()


    n_images = len(image_files)
    fig, axes = plt.subplots(n_images, 3, figsize=(9, 5 * n_images))
    if n_images == 1:
        axes = np.expand_dims(axes, axis=0)
    
    for i in range(n_images):
        axes[i, 0].imshow(part1_results[i], cmap="gray")
        axes[i, 0].set_title(f"Image {i+1} - Part 1: Mask")
        axes[i, 0].axis("off")
        
        image_rgb, cell_locations = part2_results[i]
        axes[i, 1].imshow(image_rgb)
        for (x, y) in cell_locations:
            axes[i, 1].plot(x, y, "ro", markersize=4)
        axes[i, 1].set_title(f"Image {i+1} - Part 2: Cell Locations")
        axes[i, 1].axis("off")
        
        axes[i, 2].imshow(part3_results[i], cmap="nipy_spectral")
        axes[i, 2].set_title(f"Image {i+1} - Part 3: Segmentation")
        axes[i, 2].axis("off")
        
    plt.tight_layout()
    plt.savefig("output/results.png", dpi=100)
    plt.show()

    # Summary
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
