import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
@st.cache_resource
def load_pneumonia_model():
    return load_model("best_mobilenet.keras")

model = load_pneumonia_model()
IMG_SIZE = 224  # must match training size

# Function to preprocess image
def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # shape (1, 224, 224, 3)
    img_array = img_array / 255.0  # normalize
    return img_array, img

# Streamlit App
st.set_page_config(page_title="Pneumonia Detection", page_icon="🩻", layout="centered")

st.title("🩻 Pneumonia Detection from Chest X-rays")
st.write("Upload a chest X-ray image to check if pneumonia is detected.")

# File uploader
uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img_array, display_img = preprocess_image(uploaded_file)

    # Show uploaded image
    st.image(display_img, caption="Uploaded X-ray", use_container_width=True)

    # Predict button
    if st.button("🔍 Run Prediction"):
        prediction = model.predict(img_array)
        score = float(prediction[0][0])

        if score > 0.5:
            st.error(f"⚠️ Prediction: **PNEUMONIA** \n\n Confidence: {score:.4f}")
        else:
            st.success(f"✅ Prediction: **NORMAL** \n\n Confidence: {1-score:.4f}")

