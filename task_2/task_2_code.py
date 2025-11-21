import cv2
import numpy as np
import os

# Set up folders for input and output images
INPUT_FOLDER = "task_2_input"
OUTPUT_FOLDER = "task_2_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def get_pair_prefix(filename):
    """Get the base name from filenames like 1.jpg or 1~2.jpg"""
    if "~2" in filename:
        return filename.replace("~2.jpg", "")
    return filename.replace(".jpg", "")


def detect_changes(before_img, after_img):
    """Find differences between two images and return change areas"""
    
    # Convert both images to grayscale for comparison
    gray_before = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)

    # Calculate the absolute difference between images
    diff = cv2.absdiff(gray_before, gray_after)

    # Create a binary mask of significant changes
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # Clean up the mask to remove noise
    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)  # Fill gaps
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)   # Remove noise

    # Find the outlines of changed areas
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return contours


def process_task2():
    """Process all before/after image pairs and highlight the changes"""
    
    files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".jpg")]
    pairs = {}

    # Group files by their base names (like "1" for both "1.jpg" and "1~2.jpg")
    for f in files:
        base = get_pair_prefix(f)
        pairs.setdefault(base, []).append(f)

    for base, group in pairs.items():
        before_file = f"{base}.jpg"     # Original image
        after_file = f"{base}~2.jpg"    # Modified image

        if before_file not in group or after_file not in group:
            print(f"[SKIP] Missing before or after image for {base}")
            continue

        print(f"Processing: {base}")

        before_path = os.path.join(INPUT_FOLDER, before_file)
        after_path = os.path.join(INPUT_FOLDER, after_file)

        before_img = cv2.imread(before_path)
        after_img = cv2.imread(after_path)

        if before_img is None or after_img is None:
            print(f"[ERROR] Could not read images for {base}")
            continue

        # Find all the changed areas
        contours = detect_changes(before_img, after_img)

        # Draw red boxes around significant changes
        annotated = after_img.copy()
        for cnt in contours:
            if cv2.contourArea(cnt) < 500:  # Skip tiny changes (probably noise)
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 3)

        # Save the annotated image
        out_path = os.path.join(OUTPUT_FOLDER, f"{base}~3.jpg")
        cv2.imwrite(out_path, annotated)

        print(f"[DONE] Saved → {out_path}")


if __name__ == "__main__":
    process_task2()
