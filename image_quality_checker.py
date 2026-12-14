
import numpy as np
import cv2

def assess_image_quality(image):

    # Convert RGB image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # 1. Brightness
    brightness = float(np.mean(gray))

    # 2. Contrast
    contrast = float(np.std(gray))

    # 3. Sharpness using Laplacian variance
    sharpness = float(cv2.Laplacian(
        gray, cv2.CV_64F
    ).var())

    # Initial heuristic thresholds
    issues = []

    if brightness < 40:
        issues.append("Image may be too dark")

    elif brightness > 220:
        issues.append("Image may be too bright")

    if contrast < 30:
        issues.append("Low image contrast")

    if sharpness < 50:
        issues.append("Image may be blurry")

    if issues:
        status = "Needs Review"
    else:
        status = "No Major Quality Flag"

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
        "status": status,
        "issues": issues
    }
