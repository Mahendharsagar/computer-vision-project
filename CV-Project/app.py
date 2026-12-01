"""Streamlit dashboard for the AI-powered smart surveillance project."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from vision import (
    decode_image,
    detect_faces,
    extract_features,
    preprocess_image,
    process_video,
    read_text,
    run_yolo,
    segment_image,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


st.set_page_config(page_title="Smart Surveillance", page_icon="📹", layout="wide")
st.title("AI-Powered Smart Surveillance")
st.caption("Computer vision dashboard: image processing, segmentation, detection, tracking, motion, and OCR.")


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_yolo_model(weights: str):
    if YOLO is None:
        raise RuntimeError("YOLO is unavailable. Install the project requirements to enable object detection.")
    return YOLO(weights)


with st.sidebar:
    st.header("Analysis settings")
    enable_faces = st.checkbox("Haar cascade face detection", value=True)
    enable_yolo = st.checkbox("YOLO object detection", value=False)
    weights = st.text_input("YOLO weights", value="yolov8n.pt", disabled=not enable_yolo)
    confidence = st.slider("YOLO confidence", 0.05, 0.95, 0.25, 0.05, disabled=not enable_yolo)
    enable_ocr = st.checkbox("Tesseract OCR", value=False)
    clusters = st.slider("Segmentation clusters", 2, 8, 4)

yolo_model = None
if enable_yolo:
    try:
        yolo_model = load_yolo_model(weights.strip())
        st.sidebar.success(f"Loaded {weights.strip()}")
    except Exception as error:
        st.sidebar.error(f"Could not load YOLO: {error}")

image_tab, video_tab = st.tabs(["Image analysis", "Video surveillance"])

with image_tab:
    uploaded_image = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="image_upload"
    )
    if uploaded_image is not None:
        try:
            original = decode_image(uploaded_image.getvalue())
            resized, gray, enhanced = preprocess_image(original)
            enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(enhanced_gray, 80, 160)
            _, threshold = cv2.threshold(
                enhanced_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            segmented = segment_image(resized, clusters)
            descriptor, orb_count, keypoint_image = extract_features(gray)
            face_image, face_count = detect_faces(enhanced) if enable_faces else (resized, 0)
            yolo_image, detections = (
                run_yolo(yolo_model, resized, confidence)
                if yolo_model is not None
                else (resized, [])
            )
            recognized_text = read_text(enhanced) if enable_ocr else ""

            st.subheader("Processed views")
            columns = st.columns(3)
            views = [
                ("Original / resized", resized),
                ("Enhanced grayscale", enhanced),
                ("Canny edges", edges),
                ("Otsu threshold", threshold),
                ("K-means segmentation", segmented),
                ("HOG + ORB keypoints", keypoint_image),
                ("Haar face detection", face_image),
                ("YOLO detections", yolo_image),
            ]
            for index, (label, frame) in enumerate(views):
                with columns[index % 3]:
                    if frame.ndim == 2:
                        st.image(frame, caption=label, use_container_width=True)
                    else:
                        st.image(frame, caption=label, channels="BGR", use_container_width=True)

            st.subheader("Feature extraction")
            metric_columns = st.columns(3)
            metric_columns[0].metric("HOG descriptor length", f"{len(descriptor):,}")
            metric_columns[1].metric("ORB keypoints", orb_count)
            metric_columns[2].metric("Faces detected", face_count)
            figure, axis = plt.subplots(figsize=(10, 2.5))
            axis.plot(descriptor, linewidth=0.6)
            axis.set(title="HOG descriptor values", xlabel="Feature index", ylabel="Magnitude")
            axis.grid(alpha=0.2)
            st.pyplot(figure)
            plt.close(figure)

            st.subheader("Object detections")
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
            else:
                st.info("No YOLO objects to display. Enable YOLO in the sidebar to run object detection.")
            if enable_ocr:
                st.subheader("Extracted text")
                st.text_area("OCR output", recognized_text or "No text detected.", height=120)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

with video_tab:
    uploaded_video = st.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov", "mkv"], key="video_upload"
    )
    motion_col, flow_col, limit_col = st.columns(3)
    enable_motion = motion_col.checkbox("Background subtraction (MOG2)", value=True)
    enable_flow = flow_col.checkbox("Optical flow", value=True)
    max_frames = limit_col.number_input("Maximum frames", min_value=1, max_value=5000, value=600, step=100)
    ocr_interval = st.number_input("Run OCR every N frames", min_value=1, max_value=300, value=10)

    if uploaded_video is not None:
        st.caption("Video object detection uses YOLO tracking (ByteTrack) when YOLO is enabled.")
        if st.button("Process video", type="primary"):
            input_path: str | None = None
            output_path: str | None = None
            progress = st.progress(0.0, text="Preparing video...")
            try:
                with tempfile.NamedTemporaryFile(suffix=Path(uploaded_video.name).suffix, delete=False) as source:
                    source.write(uploaded_video.getvalue())
                    input_path = source.name
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as destination:
                    output_path = destination.name
                summary = process_video(
                    input_path,
                    output_path,
                    model=yolo_model,
                    confidence=confidence,
                    enable_faces=enable_faces,
                    enable_motion=enable_motion,
                    enable_optical_flow=enable_flow,
                    enable_ocr=enable_ocr,
                    ocr_interval=int(ocr_interval),
                    max_frames=int(max_frames),
                    progress_callback=lambda value: progress.progress(value, text="Processing frames..."),
                )
                progress.progress(1.0, text="Processing complete")
                st.subheader("Processed video")
                st.video(Path(output_path).read_bytes(), format="video/mp4")
                st.download_button(
                    "Download processed video",
                    data=Path(output_path).read_bytes(),
                    file_name="surveillance_output.mp4",
                    mime="video/mp4",
                )
                st.subheader("Analysis summary")
                summary_columns = st.columns(4)
                summary_columns[0].metric("Frames processed", summary["frames_processed"])
                summary_columns[1].metric("Duration (seconds)", summary["duration_seconds"])
                summary_columns[2].metric("Face detections", summary["face_detections"])
                summary_columns[3].metric("Unique tracked objects", summary["unique_tracks"])
                if summary["object_counts"]:
                    st.write("YOLO detections by class (frame-level):")
                    st.dataframe(
                        pd.DataFrame(
                            [{"class": name, "detections": count} for name, count in summary["object_counts"].items()]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                if summary["detections"]:
                    st.dataframe(pd.DataFrame(summary["detections"]), use_container_width=True, hide_index=True)
                if summary["recognized_text"]:
                    st.subheader("OCR by frame")
                    st.text_area("Recognized text", "\n\n".join(summary["recognized_text"]), height=180)
                if summary["truncated"]:
                    st.warning(f"Processing stopped at the {max_frames}-frame limit.")
            except (OSError, RuntimeError, ValueError) as error:
                st.error(str(error))
            finally:
                progress.empty()
                for temporary_path in (input_path, output_path):
                    if temporary_path:
                        Path(temporary_path).unlink(missing_ok=True)

st.divider()
st.caption("YOLO weights are provided by Ultralytics. Haar Cascade uses OpenCV's bundled frontal-face classifier.")
