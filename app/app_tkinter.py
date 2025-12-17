import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json

MODEL_PATH = "D:/handwriting_recognition/saved_models/mobilenetv2_handwriting.h5"
LABEL_MAP_PATH = "D:/handwriting_recognition/saved_models/label_map.json"

# ======= LOAD MODEL =======
model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)
idx_to_label = {int(v): k for k, v in label_map.items()}

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = model.predict(img_array)
    pred_idx = np.argmax(preds)
    confidence = np.max(preds)
    label = idx_to_label.get(pred_idx, "Unknown")
    return label, confidence

# ======= GUI =======
root = tk.Tk()
root.title("✍️ Handwriting Recognition")

def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
    if not file_path:
        return
    img = Image.open(file_path).resize((224, 224))
    tk_img = ImageTk.PhotoImage(img)
    img_label.config(image=tk_img)
    img_label.image = tk_img

    label, conf = predict_image(file_path)
    result_label.config(text=f"Kết quả: {label}\nĐộ tin cậy: {conf:.2f}")

Button(root, text="Chọn ảnh", command=open_image, font=("Arial", 12)).pack(pady=10)
img_label = Label(root)
img_label.pack()
result_label = Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

root.mainloop()
