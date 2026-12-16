
import re
import cv2
import numpy as np


# ==========================================
# 1. EXTRACT NUMBERS FROM OCR
# ==========================================

def extract_number(text):

    text = str(text).upper().strip()

    text = text.replace("O", "0")
    text = text.replace("I", "1")
    text = text.replace(",", ".")
    text = text.replace(":", ".")

    match = re.search(r"\d+(?:\.\d+)?", text)

    if not match:
        return None

    number_text = match.group()
    value = float(number_text)

    # Correct OCR readings such as 60 -> 6.0
    if "." not in number_text:
        if 10 <= value <= 100 and value % 5 == 0:
            value /= 10.0

    return value


# ==========================================
# 2. DETECT GAUGE MARKINGS
# ==========================================

def detect_anchors(image, reader):

    results = reader.readtext(
        image,
        detail=1,
        paragraph=False
    )

    detections = []

    for bbox, text, confidence in results:

        value = extract_number(text)

        if value is None or confidence < 0.20:
            continue

        points = np.asarray(bbox).reshape(-1, 2)

        detections.append({
            "value": value,
            "x": int(np.mean(points[:, 0])),
            "y": int(np.mean(points[:, 1])),
            "confidence": float(confidence),
            "text": text
        })

    if len(detections) < 2:
        raise ValueError(
            "At least two gauge numbers must be readable."
        )

    # Find the densest vertical group.

    groups = [
        [
            d for d in detections
            if abs(d["x"] - item["x"]) < 150
        ]
        for item in detections
    ]

    anchors = max(groups, key=len)

    anchors.sort(key=lambda d: d["y"])

    # Remove duplicate positions.

    filtered = []

    for item in anchors:

        if not filtered:
            filtered.append(item)

        elif abs(
            item["y"] - filtered[-1]["y"]
        ) > 12:

            filtered.append(item)

        elif item["confidence"] > filtered[-1]["confidence"]:

            filtered[-1] = item

    # Remove duplicate values.

    unique = []

    for item in filtered:

        if not any(
            abs(item["value"] - a["value"]) < 0.01
            for a in unique
        ):
            unique.append(item)

    if len(unique) < 2:
        raise ValueError(
            "Could not identify two different gauge readings."
        )

    return unique


# ==========================================
# 3. CALIBRATE GAUGE
# ==========================================


def calibrate_gauge(anchors):

    # Step 1: Check whether at least two readings are available
    if len(anchors) < 2:
        raise ValueError("At least two gauge readings are required.")

    # Step 2: Extract pixel positions and gauge values
    pixel_positions = np.array(
        [a["y"] for a in anchors],
        dtype=float
    )

    gauge_values = np.array(
        [a["value"] for a in anchors],
        dtype=float
    )

    # Step 3: Check whether pixel positions are different
    if len(np.unique(pixel_positions)) < 2:
        raise ValueError("Gauge pixel positions are invalid.")

    # Step 4: Calculate slope and intercept using linear regression
    slope, intercept = np.polyfit(
        pixel_positions,
        gauge_values,
        1
    )

    # Step 5: Calculate calibration error
    predicted_values = slope * pixel_positions + intercept

    calibration_error = np.mean(
        np.abs(gauge_values - predicted_values)
    )

    # Step 6: Return calibration results
    return (
        float(slope),
        float(intercept),
        float(calibration_error)
    )


# ==========================================
# 4. IMPROVED WATERLINE DETECTION
# ==========================================



def detect_waterline(rgb, anchors, gauge_x):

    # Step 1: Get image dimensions
    height, width = rgb.shape[:2]

    # Step 2: Select a small region beside the gauge
    x1 = gauge_x + 45
    x2 = gauge_x + 65

    # If the region goes outside the image, use the left side
    if x2 >= width - 2:
        x1 = gauge_x - 75
        x2 = gauge_x - 55

    x1 = max(1, min(x1, width - 3))
    x2 = max(x1 + 2, min(x2, width - 1))

    if x2 - x1 < 5:
        raise ValueError("Cannot locate gauge surface.")

    # Step 3: Extract the selected image region
    strip = rgb[:, x1:x2]

    # Step 4: Convert the region into grayscale
    gray = cv2.cvtColor(
        strip,
        cv2.COLOR_RGB2GRAY
    )

    # Step 5: Calculate average brightness for each row
    profile = np.mean(gray, axis=1)

    # Step 6: Smooth the brightness values
    profile = cv2.GaussianBlur(
        profile.reshape(-1, 1),
        (1, 9),
        0
    ).flatten()

    # Step 7: Identify the gauge reading area
    anchor_ys = sorted(
        a["y"] for a in anchors
    )

    top = max(20, anchor_ys[0] + 5)
    bottom = min(height - 10, anchor_ys[-1] - 5)

    # Step 8: Compare brightness above and below each row
    window = 10
    best_score = 0
    waterline_y = None

    for y in range(top + window, bottom - window):

        above = profile[y - window:y - 2]
        below = profile[y + 2:y + window]

        if len(above) == 0 or len(below) == 0:
            continue

        brightness_above = np.mean(above)
        brightness_below = np.mean(below)

        # Calculate brightness change
        difference = brightness_above - brightness_below

        # Select the strongest bright-to-dark transition
        if difference > best_score:
            best_score = difference
            waterline_y = y

    # Step 9: Check whether a waterline was detected
    if waterline_y is None or best_score < 5:
        raise ValueError(
            "Waterline could not be detected. "
            "Try manual detection or upload a clearer image."
        )

    # Step 10: Return the detected waterline
    return (
        int(waterline_y),
        float(best_score),
        (x1, x2)
    )



# ==========================================
# 5. MAIN DETECTION FUNCTION
# ==========================================


def detect_gauge(
    image,
    reader,
    unit="cm",
    manual_waterline_y=None
):

    rgb = np.asarray(
        image.convert("RGB")
    )

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Invalid image.")

    height, width = rgb.shape[:2]

    if height < 120 or width < 120:
        raise ValueError("Image resolution is too small.")

    # STEP 1: OCR DETECTION

    anchors = detect_anchors(
        rgb,
        reader
    )

    # STEP 2: GAUGE CALIBRATION

    slope, intercept, calibration_error = (
        calibrate_gauge(anchors)
    )

    gauge_x = int(
        np.median(
            [a["x"] for a in anchors]
        )
    )

    # STEP 3: AUTOMATIC OR MANUAL WATERLINE

    if manual_waterline_y is not None:

        waterline_y = int(manual_waterline_y)

        if not 0 <= waterline_y < height:
            raise ValueError(
                "Manual waterline position is outside the image."
            )

        transition_score = 0.0

        sample_strip = None

        detection_mode = "Manual"

    else:

        waterline_y, transition_score, sample_strip = (
            detect_waterline(
                rgb,
                anchors,
                gauge_x
            )
        )

        detection_mode = "Automatic"

    # STEP 4: CALCULATE WATER LEVEL

    water_level = (
        slope * waterline_y + intercept
    )

    # STEP 5: ANNOTATE IMAGE

    annotated = cv2.cvtColor(
        rgb.copy(),
        cv2.COLOR_RGB2BGR
    )

    y_top = max(
        0,
        min(a["y"] for a in anchors) - 35
    )

    y_bottom = min(
        height - 1,
        max(a["y"] for a in anchors) + 35
    )

    # CYAN: Gauge reference line

    cv2.line(
        annotated,
        (gauge_x, y_top),
        (gauge_x, y_bottom),
        (255, 255, 0),
        2
    )

    # YELLOW: OCR markings

    for a in anchors:

        cv2.circle(
            annotated,
            (a["x"], a["y"]),
            5,
            (0, 255, 255),
            -1
        )

        cv2.putText(
            annotated,
            f'{a["value"]:g}',
            (
                min(width - 65, a["x"] + 8),
                max(18, a["y"] - 5)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

    # RED: Waterline

    cv2.line(
        annotated,
        (max(0, gauge_x - 30), waterline_y),
        (min(width - 1, gauge_x + 250), waterline_y),
        (0, 0, 255),
        3
    )

    # GREEN: Intersection

    cv2.circle(
        annotated,
        (gauge_x, waterline_y),
        9,
        (0, 255, 0),
        -1
    )

    # Display calculated reading

    cv2.putText(
        annotated,
        f"Water Level: {water_level:.2f} {unit}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    # STEP 6: QUALITY INDICATOR

    quality = int(
        np.clip(
            90
            - min(35, calibration_error * 4)
            + min(8, len(anchors) - 2),
            35,
            98
        )
    )

    # STEP 7: RETURN RESULTS

    return {

        "annotated": cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        ),

        "water_level": float(water_level),

        "waterline_y": int(waterline_y),

        "gauge_x": int(gauge_x),

        "anchors": anchors,

        "unit": unit,

        "calibration_error": float(
            calibration_error
        ),

        "ocr_count": len(anchors),

        "detection_quality": quality,

        "transition_score": float(
            transition_score
        ),

        "sample_strip": sample_strip,

        "slope": float(slope),

        "intercept": float(intercept),

        "detection_mode": detection_mode
    }
