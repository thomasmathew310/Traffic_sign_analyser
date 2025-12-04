import os
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_sign_cnn.h5")

IMG_SIZE = 32

CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5t",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles > 3.5t prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles > 3.5t",
}

# -------------------------------------------------
# MODEL LOADING (cached)
# -------------------------------------------------
@st.cache_resource
def load_cnn_model():
    model = load_model(MODEL_PATH)
    return model

# -------------------------------------------------
# PREPROCESSING (match training: BGR -> resize -> /255)
# -------------------------------------------------
def preprocess_image_for_model(img_rgb: np.ndarray) -> np.ndarray:
    """
    img_rgb: numpy array in RGB, as given by PIL / Streamlit.
    Returns: array of shape (1, 32, 32, 3) in BGR / 255, like training.
    """
    if img_rgb.ndim == 2:  # grayscale -> RGB
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)

    if img_rgb.shape[-1] == 4:  # RGBA -> RGB
        img_rgb = img_rgb[..., :3]

    # Convert to BGR because training used cv2.imread (BGR)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))

    img = img_bgr.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------
def main():
    st.title("🚦 German traffic sign Classifier")
    st.write("Upload an image of a traffic sign and I’ll predict which sign it is.")

    uploaded_file = st.file_uploader(
        "Upload a traffic sign image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        # Show image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded image", use_column_width=True)

        # Convert to numpy (RGB)
        img_rgb = np.array(image)

        # Preprocess
        x = preprocess_image_for_model(img_rgb)

        # Load model
        with st.spinner("Running prediction..."):
            model = load_cnn_model()
            preds = model.predict(x)[0]  # shape (43,)

        class_id = int(np.argmax(preds))
        confidence = float(np.max(preds))
        label = CLASS_NAMES.get(class_id, f"Class {class_id}")

        st.subheader("Prediction")
        st.write(f"**Class ID:** {class_id}")
        st.write(f"**Label:** {label}")
        st.write(f"**Confidence:** `{confidence:.4f}`")

        # Top-3 table
        st.subheader("Top-3 predictions")
        top3_idx = preds.argsort()[-3:][::-1]
        for idx in top3_idx:
            idx = int(idx)
            st.write(
                f"- `{idx:2d}` → **{CLASS_NAMES.get(idx, f'Class {idx}')}** "
                f"(`{preds[idx]:.4f}`)"
            )

    else:
        st.info("👆 Upload an image file to get started.")

if __name__ == "__main__":
    main()
