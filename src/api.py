import os
import io

import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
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
# FASTAPI APP
# -------------------------------------------------
app = FastAPI(title="Traffic Sign Classifier API")

# Load model once at startup (global)
model = load_model(MODEL_PATH)


# -------------------------------------------------
# PREPROCESSING (match training: BGR -> resize -> /255)
# -------------------------------------------------
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Takes raw image bytes from UploadFile and returns
    a (1, 32, 32, 3) float32 array ready for model.predict().
    """

    # PIL reads as RGB
    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    img_rgb = np.array(image)

    # Convert RGB -> BGR (because training used cv2.imread = BGR)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))

    img = img_bgr.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)  # (1, 32, 32, 3)
    return img


# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.get("/")
async def health_check():
    return {"status": "ok", "message": "Traffic Sign Classifier API is running."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Basic content-type check
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Upload PNG or JPG.",
        )

    # Read file bytes
    file_bytes = await file.read()

    # Preprocess
    x = preprocess_image(file_bytes)

    # Predict
    preds = model.predict(x)[0]  # shape (43,)

    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label = CLASS_NAMES.get(class_id, f"Class {class_id}")

    # Top-3
    top3_idx = preds.argsort()[-3:][::-1]
    top3 = []
    for idx in top3_idx:
        idx = int(idx)
        top3.append(
            {
                "class_id": idx,
                "label": CLASS_NAMES.get(idx, f"Class {idx}"),
                "confidence": float(preds[idx]),
            }
        )

    return JSONResponse(
        {
            "class_id": class_id,
            "label": label,
            "confidence": confidence,
            "top3": top3,
        }
    )


# Optional: allow "python api.py" to run server directly
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
