# Lab 3: Image Convolution
# ใช้ Template 2 แบบ เพื่อสกัดคุณลักษณะเด่นของภาพ

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# 1. ค้นหารูปภาพทั้งหมดในโฟลเดอร์ images
script_dir = os.path.dirname(os.path.abspath(__file__))
image_dir = os.path.join(script_dir, "images")
output_dir = os.path.join(script_dir, "outputs")
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
image_files = sorted(
    filename for filename in os.listdir(image_dir)
    if filename.lower().endswith(image_extensions)
)

if not image_files:
    raise FileNotFoundError(f"ไม่พบไฟล์ภาพในโฟลเดอร์ {image_dir}")

# 2. กำหนด Template ทั้ง 2 แบบ

# Template 1: Edge Detection
kernel1 = np.array([
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
], dtype=np.float32)

# Template 2: Weighted Smoothing
kernel2 = np.array([
    [1,  3, 1],
    [3, 16, 3],
    [1,  3, 1]
], dtype=np.float32)
kernel2 = kernel2 / 32

# 3. ประมวลผลภาพแต่ละไฟล์
os.makedirs(output_dir, exist_ok=True)
processed_count = 0

for image_name in image_files:
    image_path = os.path.join(image_dir, image_name)
    image = cv2.imread(image_path)

    if image is None:
        try:
            with Image.open(image_path) as source_image:
                image = cv2.cvtColor(
                    np.array(source_image.convert("RGB")),
                    cv2.COLOR_RGB2BGR
                )
        except OSError as error:
            print(f"อ่านไฟล์ภาพไม่ได้: {image_path} ({error})")
            continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # ทำ Convolution ด้วย Template 1: Edge Detection
    result1 = cv2.filter2D(gray, cv2.CV_32F, kernel1)
    edge_image = np.abs(result1)
    edge_image = cv2.normalize(
        edge_image, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # ทำ Convolution ด้วย Template 2: Weighted Smoothing
    result2 = cv2.filter2D(gray, cv2.CV_32F, kernel2)
    smooth_image = np.clip(result2, 0, 255).astype(np.uint8)

    image_name_without_extension = os.path.splitext(image_name)[0]
    edge_path = os.path.join(
        output_dir, f"{image_name_without_extension}_edge_detection.jpg"
    )
    smoothing_path = os.path.join(
        output_dir, f"{image_name_without_extension}_smoothing.jpg"
    )
    comparison_path = os.path.join(
        output_dir, f"{image_name_without_extension}_comparison.jpg"
    )

    if not cv2.imwrite(edge_path, edge_image):
        raise OSError(f"บันทึกไฟล์ไม่ได้: {edge_path}")
    if not cv2.imwrite(smoothing_path, smooth_image):
        raise OSError(f"บันทึกไฟล์ไม่ได้: {smoothing_path}")

    # แสดงผลภาพเปรียบเทียบ
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(original_rgb)
    plt.title(f"Original Image: {image_name}")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(edge_image, cmap="gray")
    plt.title("Template 1: Edge Detection")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(smooth_image, cmap="gray")
    plt.title("Template 2: Smoothing")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(gray, cmap="gray")
    plt.imshow(edge_image, cmap="hot", alpha=0.5)
    plt.title("Edge Feature Highlight")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(comparison_path, dpi=300)
    processed_count += 1
    print(f"ประมวลผลแล้ว: {image_name}")

if processed_count == 0:
    raise RuntimeError(f"ไม่สามารถอ่านไฟล์ภาพใด ๆ ในโฟลเดอร์ {image_dir}")

plt.show()

print(f"Convolution completed! ประมวลผลทั้งหมด {processed_count} รูป")
print(f"บันทึกผลลัพธ์ไว้ในโฟลเดอร์ {output_dir}")
