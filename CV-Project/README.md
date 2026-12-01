# AI-Powered Smart Surveillance and Object Detection

A Streamlit application that brings the Computer Vision assignment modules together in an interactive image and video dashboard.

## Features

- Image decoding, resizing, grayscale conversion, and CLAHE enhancement
- Canny edge detection, Otsu thresholding, and K-means color segmentation
- HOG descriptor extraction and ORB keypoint visualization
- OpenCV Haar Cascade face detection
- Ultralytics YOLO object detection on images and ByteTrack object tracking on video
- MOG2 background subtraction and Farneback dense optical flow on video
- Optional Tesseract OCR for images and sampled video frames
- Processed image views, detection tables, video preview, and downloadable video output

## Setup

Use Python 3.10 or later. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first YOLO run may download the selected weights (default: `yolov8n.pt`). An internet connection may be needed for that download. To enable OCR, also install the **Tesseract OCR executable** for your operating system; the `pytesseract` Python package alone is not sufficient. OCR and YOLO are optional and can be left disabled.

## Usage

1. Open the **Image analysis** tab and upload an image to inspect its processed views, HOG/ORB features, and optional face/object/OCR results.
2. Open **Video surveillance**, upload a video, select motion/flow/OCR options, and choose **Process video**.
3. If YOLO is enabled, video detections are tracked with ByteTrack IDs. Use the download button to save the annotated MP4.
4. The video frame limit defaults to 600 to keep processing manageable; increase it for longer clips.

Run the focused checks with:

```powershell
python -m unittest discover -s tests -v
```

## Algorithms at a glance

- **CLAHE** improves local grayscale contrast; **Canny** finds edges and **Otsu** selects a binary threshold automatically.
- **K-means** groups pixels by Lab color to create a simple unsupervised segmentation.
- **HOG** summarizes local gradient directions; **ORB** finds rotation-aware binary keypoint descriptors.
- **Haar Cascade** detects frontal faces with OpenCV's bundled Viola–Jones classifier.
- **YOLO** predicts object classes and boxes; **ByteTrack** associates detections between video frames.
- **MOG2** estimates a changing background; **Farneback optical flow** estimates dense pixel motion.
- **Tesseract** recognizes text from an image or periodically sampled video frames.

## Notes

- Video input and output use OpenCV codecs available on the host. If MP4 writing is unavailable, install an OpenCV build with FFmpeg support.
- Model inference and optical flow can be compute-intensive. For a live demonstration, use a short, low-resolution clip.
- The application displays detections for analysis and demonstration; it is not intended for consequential or covert surveillance.
