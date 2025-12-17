import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import json
import io

# ========================
#  CẤU HÌNH ĐƯỜNG DẪN
# ========================
MODEL_PATH = r"D:\handwriting_recognition\saved_models\mobilenetv2_handwriting.h5"
LABEL_MAP_PATH = r"D:\handwriting_recognition\saved_models\label_map.json"

# ========================
#  HÀM LOAD MODEL & LABEL MAP
# ========================
@st.cache_resource
def load_handwriting_model():
    st.info(" Đang tải mô hình nhận dạng chữ viết tay...")
    model = load_model(MODEL_PATH)
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    idx_to_label = {int(v): k for k, v in label_map.items()}
    st.success(" Mô hình và label map đã sẵn sàng!")
    return model, idx_to_label

model, idx_to_label = load_handwriting_model()

# ========================
#  GIAO DIỆN STREAMLIT
# ========================
st.title(" Handwriting Recognition - Multi Image Demo")
st.write("Tải **nhiều ảnh chữ viết tay** để xem dự đoán từ mô hình MobileNetV2.")

uploaded_files = st.file_uploader(
    "Chọn một hoặc nhiều ảnh từ máy tính:",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

# ========================
#  HÀM XỬ LÝ VÀ DỰ ĐOÁN
# ========================
def predict_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = model.predict(img_array)
    pred_idx = np.argmax(preds)
    confidence = np.max(preds)
    label = idx_to_label.get(pred_idx, "Unknown")
    return img, label, confidence

# ========================
#  DỰ ĐOÁN VÀ HIỂN THỊ KẾT QUẢ
# ========================
if uploaded_files:
    st.write(f" Đã tải {len(uploaded_files)} ảnh. Đang dự đoán...")

    cols = st.columns(3)  # hiển thị ảnh dạng lưới 3 cột

    for i, uploaded_file in enumerate(uploaded_files):
        img_bytes = uploaded_file.read()
        img, label, confidence = predict_image(img_bytes)

        with cols[i % 3]:
            st.image(img, caption=uploaded_file.name, use_container_width=True)
            st.markdown(
                f"**Dự đoán:** `{label}`  \n"
                f"**Độ tin cậy:** `{confidence:.2f}`",
                unsafe_allow_html=True
            )

else:
    st.info(" Hãy tải lên một hoặc nhiều ảnh để bắt đầu nhận dạng.")
