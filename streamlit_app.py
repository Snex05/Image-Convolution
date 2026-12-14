from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def process_image(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edge_kernel = np.array(
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32
    )
    smoothing_kernel = np.array(
        [[1, 3, 1], [3, 16, 3], [1, 3, 1]], dtype=np.float32
    ) / 32

    edge_result = cv2.filter2D(gray, cv2.CV_32F, edge_kernel)
    edge_image = cv2.normalize(
        np.abs(edge_result), None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    smoothing_result = cv2.filter2D(gray, cv2.CV_32F, smoothing_kernel)
    smoothing_image = np.clip(smoothing_result, 0, 255).astype(np.uint8)

    edge_color = cv2.cvtColor(
        cv2.applyColorMap(edge_image, cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB
    )
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(gray_rgb, 0.5, edge_color, 0.5, 0)
    return edge_image, smoothing_image, overlay


def to_png_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


st.set_page_config(page_title="Image Convolution Lab", page_icon="🖼️", layout="wide")
st.title("Lab 3: Image Convolution")
st.write("ทดลองใช้ Convolution สำหรับตรวจจับขอบภาพและปรับภาพให้เรียบ")

image_source = st.sidebar.radio("เลือกแหล่งที่มาของภาพ", ["ภาพตัวอย่าง", "อัปโหลดภาพ"])

try:
    if image_source == "ภาพตัวอย่าง":
        image_files = sorted(
            path
            for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            st.error("ไม่พบไฟล์ภาพตัวอย่างในโฟลเดอร์ images")
            st.stop()

        selected_image = st.sidebar.selectbox(
            "เลือกภาพ", image_files, format_func=lambda path: path.name
        )
        with Image.open(selected_image) as source_image:
            image = source_image.convert("RGB")
        image_name = selected_image.stem
    else:
        uploaded_file = st.sidebar.file_uploader(
            "เลือกรูปภาพ", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
        )
        if uploaded_file is None:
            st.info("อัปโหลดภาพจากแถบด้านข้างเพื่อเริ่มประมวลผล")
            st.stop()
        with Image.open(uploaded_file) as source_image:
            image = source_image.convert("RGB")
        image_name = Path(uploaded_file.name).stem
except OSError as error:
    st.error(f"เปิดไฟล์ภาพไม่ได้: {error}")
    st.stop()

original_rgb = np.asarray(image, dtype=np.uint8)
edge_image, smoothing_image, overlay = process_image(original_rgb)

columns = st.columns(2)
columns[0].image(original_rgb, caption=f"ภาพต้นฉบับ: {image_name}", width="stretch")
columns[1].image(edge_image, caption="Template 1: Edge Detection", clamp=True, width="stretch")
columns[0].image(smoothing_image, caption="Template 2: Smoothing", clamp=True, width="stretch")
columns[1].image(overlay, caption="Edge Feature Highlight", width="stretch")

st.subheader("ดาวน์โหลดผลลัพธ์")
download_columns = st.columns(2)
download_columns[0].download_button(
    "ดาวน์โหลดภาพตรวจจับขอบ",
    to_png_bytes(edge_image),
    file_name=f"{image_name}_edge_detection.png",
    mime="image/png",
)
download_columns[1].download_button(
    "ดาวน์โหลดภาพปรับเรียบ",
    to_png_bytes(smoothing_image),
    file_name=f"{image_name}_smoothing.png",
    mime="image/png",
)
