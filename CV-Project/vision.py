"""Computer-vision operations used by the Streamlit dashboard."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

try:
    import pytesseract
except ImportError:
    pytesseract = None


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image


def preprocess_image(image: np.ndarray, max_width: int = 1280) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")
    height, width = image.shape[:2]
    if width > max_width:
        new_height = max(1, round(height * max_width / width))
        image = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
    return image, gray, enhanced


def segment_image(image: np.ndarray, clusters: int = 4) -> np.ndarray:
    if not 2 <= clusters <= 8:
        raise ValueError("The number of segmentation clusters must be between 2 and 8.")
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape((-1, 3))
    model = MiniBatchKMeans(n_clusters=clusters, random_state=42, n_init=3, batch_size=2048)
    labels = model.fit_predict(pixels)
    segmented_lab = model.cluster_centers_[labels].reshape((height, width, 3)).astype(np.uint8)
    return cv2.cvtColor(segmented_lab, cv2.COLOR_LAB2BGR)


def extract_features(gray: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    hog_image = cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA)
    normalized = hog_image.astype(np.float32) / 255.0
    gradient_x = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=1)
    gradient_y = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gradient_x, gradient_y, angleInDegrees=True)
    angle %= 180.0

    bin_position = angle * (9.0 / 180.0)
    lower_bin = np.floor(bin_position).astype(np.int32) % 9
    upper_bin = (lower_bin + 1) % 9
    upper_weight = bin_position - np.floor(bin_position)
    y_indices, x_indices = np.indices(angle.shape)
    cell_indices = (y_indices // 8) * 8 + (x_indices // 8)
    cell_histograms = np.zeros((16 * 8, 9), dtype=np.float32)
    np.add.at(
        cell_histograms,
        (cell_indices.ravel(), lower_bin.ravel()),
        (magnitude * (1.0 - upper_weight)).ravel(),
    )
    np.add.at(
        cell_histograms,
        (cell_indices.ravel(), upper_bin.ravel()),
        (magnitude * upper_weight).ravel(),
    )
    cell_histograms = cell_histograms.reshape((16, 8, 9))

    blocks = []
    for cell_y in range(15):
        for cell_x in range(7):
            block = cell_histograms[cell_y : cell_y + 2, cell_x : cell_x + 2].ravel().copy()
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            block = np.minimum(block, 0.2)
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            blocks.append(block)
    descriptor = np.concatenate(blocks)
    orb = cv2.ORB_create(nfeatures=500)
    keypoints, _ = orb.detectAndCompute(gray, None)
    keypoint_image = cv2.drawKeypoints(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return descriptor, len(keypoints), keypoint_image


def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load the Haar cascade classifier: {cascade_path}")
    return detector


def detect_faces(
    image: np.ndarray, detector: cv2.CascadeClassifier | None = None
) -> tuple[np.ndarray, int]:
    detector = detector or load_face_detector()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        cv2.equalizeHist(gray),
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    annotated = image.copy()
    for x, y, width, height in faces:
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 220, 0), 2)
    return annotated, len(faces)


def parse_yolo_result(
    result: object, image: np.ndarray | None = None
) -> tuple[np.ndarray, list[dict[str, object]]]:
    annotated = result.plot(img=image) if image is not None else result.plot()
    boxes = result.boxes
    detections: list[dict[str, object]] = []
    if boxes is None:
        return annotated, detections
    coords = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id
    ids = track_ids.int().cpu().tolist() if track_ids is not None else [None] * len(coords)
    names = result.names
    for (x1, y1, x2, y2), confidence, class_id, track_id in zip(
        coords, confidences, class_ids, ids
    ):
        detections.append(
            {
                "class": names[int(class_id)],
                "confidence": round(float(confidence), 3),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "track_id": track_id,
            }
        )
    return annotated, detections


def run_yolo(model: object, image: np.ndarray, confidence: float) -> tuple[np.ndarray, list[dict[str, object]]]:
    results = model.predict(image, conf=confidence, verbose=False)
    if not results:
        return image.copy(), []
    return parse_yolo_result(results[0])


def read_text(image: np.ndarray) -> str:
    if pytesseract is None:
        raise RuntimeError("OCR requires pytesseract. Install the project requirements first.")
    try:
        return pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract OCR is not installed or is not on PATH. Install the Tesseract executable "
            "and restart the app."
        ) from error


def process_video(
    input_path: str,
    output_path: str,
    *,
    model: object | None = None,
    confidence: float = 0.25,
    enable_faces: bool = True,
    enable_motion: bool = True,
    enable_optical_flow: bool = True,
    enable_ocr: bool = False,
    ocr_interval: int = 10,
    max_frames: int = 600,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, object]:
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise ValueError("The uploaded video could not be opened.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(reported_frames, max_frames) if reported_frames > 0 else max_frames
    writer: cv2.VideoWriter | None = None
    background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=True)
    previous_gray: np.ndarray | None = None
    frame_number = 0
    object_counts: Counter[str] = Counter()
    seen_track_ids: set[int] = set()
    detections: list[dict[str, object]] = []
    recognized_text: list[str] = []
    face_count = 0
    face_detector = load_face_detector() if enable_faces else None
    motion_kernel = np.ones((3, 3), dtype=np.uint8)

    try:
        while frame_number < max_frames:
            success, frame = capture.read()
            if not success:
                break
            height, width = frame.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not initialize the MP4 video writer on this system.")

            overlay = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if enable_motion:
                motion_mask = background.apply(frame)
                motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, motion_kernel)
                contours, _ = cv2.findContours(
                    motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    if cv2.contourArea(contour) >= 500:
                        x, y, box_width, box_height = cv2.boundingRect(contour)
                        cv2.rectangle(
                            overlay,
                            (x, y),
                            (x + box_width, y + box_height),
                            (255, 180, 0),
                            2,
                        )

            if enable_optical_flow and previous_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                for y in range(10, height, 24):
                    for x in range(10, width, 24):
                        dx, dy = flow[y, x]
                        if dx * dx + dy * dy >= 1.0:
                            endpoint = (int(x + dx), int(y + dy))
                            cv2.arrowedLine(overlay, (x, y), endpoint, (0, 255, 255), 1, tipLength=0.25)
            previous_gray = gray

            if enable_faces:
                overlay, faces = detect_faces(overlay, face_detector)
                face_count += faces

            if model is not None:
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    verbose=False,
                )
                if results:
                    yolo_frame, frame_detections = parse_yolo_result(results[0], image=overlay)
                    overlay = yolo_frame
                    for detection in frame_detections:
                        object_counts[str(detection["class"])] += 1
                        track_id = detection["track_id"]
                        if track_id is not None:
                            seen_track_ids.add(int(track_id))
                        detection["frame"] = frame_number + 1
                    detections.extend(frame_detections)

            if enable_ocr and frame_number % max(1, ocr_interval) == 0:
                text = read_text(frame)
                if text:
                    recognized_text.append(f"Frame {frame_number + 1}: {text}")

            writer.write(overlay)
            frame_number += 1
            if progress_callback is not None:
                progress_callback(min(frame_number / max(1, total_frames), 1.0))
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_number == 0:
        raise ValueError("No readable frames were found in the uploaded video.")
    return {
        "frames_processed": frame_number,
        "fps": fps,
        "duration_seconds": round(frame_number / fps, 2),
        "face_detections": face_count,
        "object_counts": dict(object_counts),
        "unique_tracks": len(seen_track_ids),
        "detections": detections,
        "recognized_text": recognized_text,
        "truncated": frame_number >= max_frames
        and (reported_frames == 0 or reported_frames > frame_number),
    }
