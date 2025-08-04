import streamlit as st
import cv2
import tempfile
from PIL import Image
from ultralytics import YOLO
import numpy as np
import time

# Streamlit page config
st.set_page_config(page_title="Weapon Detection", layout="centered")

# Custom dark theme styling
st.markdown("""
    <style>
        body {
            background-color: #121212;
        }
        .main {
            background-color: #121212;
            color: #ffffff;
        }
        h1, h2, h3, h4 {
            color: #00f2ff;
            text-align: center;
        }
        .stRadio > label {
            font-size: 1.2rem;
            font-weight: bold;
            color: #ffffff;
        }
        .stButton>button {
            background-color: #00f2ff;
            color: black;
            border-radius: 10px;
            font-weight: bold;
        }
        .css-1aumxhk {
            background-color: #121212;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1>🔫 AI Weapon Detection System</h1>", unsafe_allow_html=True)

# Load model
model = YOLO("yolo_detection.pt")

# Input mode selection
option = st.radio("Select Input Mode", ["🖼️ Image", "🎥 Video", "📷 Webcam"], horizontal=True)

# Image Detection
if option == "🖼️ Image":
    image_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if image_file:
        st.image(image_file, caption="Uploaded Image", use_column_width=True)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(image_file.read())
            tmp_path = tmp.name
        with st.spinner("Detecting..."):
            results = model(tmp_path)
            frame_annotated = results[0].plot()
            frame_annotated_rgb = cv2.cvtColor(frame_annotated, cv2.COLOR_BGR2RGB)
            st.image(frame_annotated_rgb, caption="Detected Weapons", use_column_width=True)

# Video Detection
elif option == "🎥 Video":
    video_file = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"])
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(video_file.read())
        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        st.markdown("### 🔄 Processing Video...")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame)
            frame_annotated = results[0].plot()
            frame_annotated_rgb = cv2.cvtColor(frame_annotated, cv2.COLOR_BGR2RGB)
            stframe.image(frame_annotated_rgb, channels="RGB", use_column_width=True)
        cap.release()

# Webcam Detection
elif option == "📷 Webcam":
    start_cam = st.toggle("Start Webcam")
    if start_cam:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()
        st.markdown("### 🟢 Live Webcam Feed")
        while start_cam:
            ret, frame = cap.read()
            if not ret:
                st.warning("No webcam detected.")
                break
            results = model(frame)
            frame_annotated = results[0].plot()
            frame_annotated_rgb = cv2.cvtColor(frame_annotated, cv2.COLOR_BGR2RGB)
            stframe.image(frame_annotated_rgb, channels="RGB", use_column_width=True)
        cap.release()
