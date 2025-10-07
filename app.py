import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# ================= Configuration =================
MODEL_PATH = "yolov8n.pt"  # pretrained YOLOv8 tiny
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

st.title("Pothole Detection")
st.write("Upload an image or use webcam to detect potholes using YOLOv8.")

# Load model
model = YOLO(MODEL_PATH)

# ================= Helper Functions =================
def draw_boxes(img_pil, results, conf_thr=CONF_THRESHOLD):
    img = np.array(img_pil.convert("RGB"))
    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_thr:
                continue
            cls = int(box.cls[0])
            cls_name = model.names.get(cls, str(cls))
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{cls_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
            cv2.putText(img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
    return Image.fromarray(img)

def detect_potholes(img_pil, conf=CONF_THRESHOLD):
    img = np.array(img_pil.convert("RGB"))
    results = model.predict(source=img, conf=conf, iou=IOU_THRESHOLD, verbose=False)
    annotated = draw_boxes(img_pil, results, conf_thr=conf)

    detections = []
    for r in results:
        for b in r.boxes:
            if float(b.conf[0]) >= conf:
                cls = int(b.cls[0])
                detections.append({
                    "class": model.names.get(cls, str(cls)),
                    "confidence": float(b.conf[0]),
                    "xyxy": [int(x) for x in b.xyxy[0].cpu().numpy()]
                })

    return annotated, detections, len(detections)

tab1, tab2 = st.tabs(["Upload Image", "Use Webcam"])

# --- Image Upload ---
with tab1:
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    conf_slider = st.slider("Confidence Threshold", min_value=0.1, max_value=0.9, value=CONF_THRESHOLD, step=0.05)

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        annotated_img, detections, total = detect_potholes(img, conf_slider)

        st.image(annotated_img, caption="Detected Potholes", use_column_width=True)
        if total == 0:
            st.text("No potholes detected.")
        else:
            summary = f"Detected {total} object(s):\n"
            for d in detections:
                summary += f"{d['class']} ({d['confidence']:.2f}) at {d['xyxy']}\n"
            st.text_area("Detection Summary", summary, height=150)

# --- Webcam Capture ---
with tab2:
    class PotholeVideoTransformer(VideoTransformerBase):
        def transform(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            annotated, _, _ = detect_potholes(img_pil, CONF_THRESHOLD)
            return cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR)

    webrtc_streamer(key="pothole", mode=WebRtcMode.SENDRECV, video_transformer_factory=PotholeVideoTransformer)
