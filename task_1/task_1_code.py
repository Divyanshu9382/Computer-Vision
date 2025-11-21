import cv2
import numpy as np
import os

# Set up input and output directories
INPUT_FOLDER = "task_1_input"
OUTPUT_FOLDER = "task_1_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def get_pair_id(filename):
    """Extract the 4-digit ID from DJI filenames like DJI_20250530121952_0009_T.JPG"""
    parts = filename.split("_")
    if len(parts) < 3:
        return None
    return parts[-2]  # This gives us the "0009" part


def align_thermal_to_rgb(thermal_img, rgb_img):
    """Use feature matching to align the thermal image with the RGB image"""
    
    # Convert both images to grayscale for feature detection
    g1 = cv2.cvtColor(thermal_img, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)

    # Find features using ORB detector
    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des1 is None or des2 is None:
        raise ValueError("Not enough features found for alignment.")

    # Match features between the two images
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    # Filter out bad matches using Lowe's ratio test
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 10:
        raise ValueError("Not enough good matches for homography.")

    # Get the matching points
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # Calculate homography matrix
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    # Apply the transformation to align the thermal image
    h, w, _ = rgb_img.shape
    aligned_thermal = cv2.warpPerspective(thermal_img, H, (w, h))

    return aligned_thermal


def process_task1():
    """Find matching thermal and RGB image pairs, then align them"""
    files = os.listdir(INPUT_FOLDER)
    thermal_files = {}
    rgb_files = {}

    # Sort files into thermal and RGB groups by their ID numbers
    for f in files:
        if not f.endswith(".JPG"):
            continue

        pair_id = get_pair_id(f)
        if pair_id is None:
            continue

        if f.endswith("_T.JPG"):  # Thermal images
            thermal_files[pair_id] = f
        elif f.endswith("_Z.JPG"):  # RGB images
            rgb_files[pair_id] = f

    # Process each matching pair
    for pid in sorted(thermal_files.keys()):
        if pid not in rgb_files:
            print(f"[SKIP] No RGB found for pair ID {pid}")
            continue

        thermal_path = os.path.join(INPUT_FOLDER, thermal_files[pid])
        rgb_path = os.path.join(INPUT_FOLDER, rgb_files[pid])

        print(f"Processing pair ID: {pid}")

        thermal = cv2.imread(thermal_path)
        rgb = cv2.imread(rgb_path)

        if thermal is None or rgb is None:
            print(f"[ERROR] Cannot read images for pair ID {pid}")
            continue

        # Make sure both images are the same size
        if thermal.shape[:2] != rgb.shape[:2]:
            thermal = cv2.resize(thermal, (rgb.shape[1], rgb.shape[0]))

        try:
            aligned = align_thermal_to_rgb(thermal, rgb)

            # Save the aligned thermal and original RGB
            out_thermal = os.path.join(OUTPUT_FOLDER, f"{pid}_AT.JPG")
            out_rgb = os.path.join(OUTPUT_FOLDER, f"{pid}_Z.JPG")

            cv2.imwrite(out_thermal, aligned)
            cv2.imwrite(out_rgb, rgb)

            print(f"[DONE] Saved aligned thermal → {out_thermal}")

        except Exception as e:
            print(f"[ERROR] Alignment failed for {pid}: {e}")


if __name__ == "__main__":
    process_task1()
