
import io
import sys
import traceback
from pathlib import Path

import streamlit as st
import easyocr
import numpy as np
import cv2

from PIL import Image


ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gauge_detection import detect_gauge


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Water Level Estimation",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 AI Staff Gauge Water Level Estimation")

st.markdown(
    "Automatic and manual water-level estimation "
    "using computer vision, OCR and gauge calibration."
)

st.info(
    "Upload a clear staff gauge image with readable "
    "numbered markings and a visible waterline."
)


# ==========================================
# LOAD EASYOCR
# ==========================================

@st.cache_resource
def load_reader():

    return easyocr.Reader(
        ["en"],
        gpu=False
    )


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded = st.file_uploader(
    "Upload Staff Gauge Image",
    type=["jpg", "jpeg", "png", "webp"]
)

unit = st.selectbox(
    "Measurement Unit",
    ["cm", "m"]
)


if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    width, height = image.size

    st.subheader("Uploaded Image")

    st.image(
        image,
        use_container_width=True
    )

    # ======================================
    # DETECTION MODE
    # ======================================

    st.subheader("Waterline Detection Mode")

    mode = st.radio(
        "Choose detection method",
        [
            "Automatic Detection",
            "Manual Detection"
        ],
        horizontal=True
    )

    manual_y = None

    # ======================================
    # MANUAL DETECTION
    # ======================================

    if mode == "Manual Detection":

        st.info(
            "Move the slider until the red line "
            "matches the actual water surface."
        )

        manual_y = st.slider(
            "Select Waterline Position (Pixel Y)",
            min_value=0,
            max_value=height - 1,
            value=height // 2,
            step=1
        )

        st.write(
            f"Selected pixel position: **{manual_y}**"
        )

        # Draw preview line.

        preview = np.array(image).copy()

        preview_bgr = cv2.cvtColor(
            preview,
            cv2.COLOR_RGB2BGR
        )

        cv2.line(
            preview_bgr,
            (0, manual_y),
            (width - 1, manual_y),
            (0, 0, 255),
            3
        )

        cv2.circle(
            preview_bgr,
            (width // 2, manual_y),
            7,
            (0, 255, 0),
            -1
        )

        preview = cv2.cvtColor(
            preview_bgr,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            preview,
            caption="Manual waterline preview (red line)",
            use_container_width=True
        )

    # ======================================
    # ANALYZE BUTTON
    # ======================================

    if st.button(
        "Analyze Water Level",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading OCR and analyzing image..."
            ):

                reader = load_reader()

                result = detect_gauge(
                    image,
                    reader,
                    unit,
                    manual_waterline_y=manual_y
                )

            st.success(
                "Water detection completed!"
            )

            # ==================================
            # RESULTS
            # ==================================

            st.subheader("Estimation Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Water Level",
                f'{result["water_level"]:.2f} {unit}'
            )

            col2.metric(
                "Gauge Markings Detected",
                result["ocr_count"]
            )

            col3.metric(
                "Detection Quality Indicator",
                f'{result["detection_quality"]}%'
            )

            st.caption(
                "Quality indicator is heuristic, "
                "not validated measurement accuracy."
            )

            st.write(
                "Detection Mode:",
                result["detection_mode"]
            )

            # ==================================
            # ANNOTATED IMAGE
            # ==================================

            st.divider()

            st.subheader(
                "Waterline Detection"
            )

            st.image(
                result["annotated"],
                caption=(
                    "Yellow = Gauge markings | "
                    "Cyan = Gauge reference | "
                    "Red = Waterline | "
                    "Green = Intersection"
                ),
                use_container_width=True
            )

            # ==================================
            # OCR TABLE
            # ==================================

            st.subheader(
                "Detected Gauge Readings"
            )

            table = []

            for anchor in result["anchors"]:

                table.append({

                    "OCR Text": anchor["text"],

                    "Gauge Value": anchor["value"],

                    "Pixel Position": anchor["y"],

                    "OCR Confidence": round(
                        anchor["confidence"],
                        3
                    )
                })

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True
            )

            # ==================================
            # CALIBRATION DETAILS
            # ==================================

            with st.expander(
                "Calibration Details"
            ):

                st.write(
                    "Calibration slope:",
                    result["slope"]
                )

                st.write(
                    "Calibration intercept:",
                    result["intercept"]
                )

                st.write(
                    "Calibration error:",
                    result["calibration_error"]
                )

                st.write(
                    "Waterline pixel:",
                    result["waterline_y"]
                )

                st.write(
                    "Gauge X position:",
                    result["gauge_x"]
                )

                st.write(
                    "Detection mode:",
                    result["detection_mode"]
                )

            # ==================================
            # DOWNLOAD IMAGE
            # ==================================

            output = io.BytesIO()

            Image.fromarray(
                result["annotated"]
            ).save(
                output,
                format="PNG"
            )

            st.download_button(
                "Download Analyzed Image",
                data=output.getvalue(),
                file_name="water_level_result.png",
                mime="image/png",
                use_container_width=True
            )

            st.warning(
                "This is an image-based estimate. "
                "Verify readings against the physical "
                "gauge before using them for flood "
                "warnings or engineering decisions."
            )

        except Exception as e:

            st.error(
                f"Analysis failed: {e}"
            )

            with st.expander(
                "Technical Error Details"
            ):

                st.code(
                    traceback.format_exc()
                )

else:

    st.info(
        "Upload an image to start water-level estimation."
    )
