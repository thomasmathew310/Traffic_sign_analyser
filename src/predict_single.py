import os
import sys
import numpy as np
import pandas as pd
import cv2
from tensorflow.keras.models import load_model

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../Traffic Sign Analyser
DATA_DIR = os.path.join(BASE_DIR, "Data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_sign_cnn.h5")
TEST_CSV = os.path.join(DATA_DIR, "Test.csv")  # same as evaluate.py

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
# PATH RESOLUTION
# -------------------------------------------------
def resolve_image_path(arg: str) -> str:
    """
    If arg is an integer string -> treat as index into Test.csv.
    Else -> treat as a path (absolute or relative), and if that fails,
            try under Data/ like evaluate.py and train.py.
    """
    arg = arg.strip().strip('"').strip("'")

    # Case 1: user passed an index like "0" or "15"
    if arg.isdigit():
        idx = int(arg)
        print(f"Interpreting '{arg}' as test image index {idx}")
        df_test = pd.read_csv(TEST_CSV)
        if idx < 0 or idx >= len(df_test):
            raise IndexError(f"Index {idx} is out of range for Test.csv (len={len(df_test)})")
        row = df_test.iloc[idx]
        rel_path = row["Path"]
        img_path = os.path.join(DATA_DIR, rel_path)
        print(f"From Test.csv row {idx}, using Path='{rel_path}'")
        return img_path

    # Case 2: treat arg as a direct path
    if os.path.exists(arg):
        return arg

    # Case 3: treat arg as dataset-relative (like the CSV Path column)
    candidate = os.path.join(DATA_DIR, arg)
    if os.path.exists(candidate):
        return candidate

    # Nothing worked
    raise FileNotFoundError(
        f"Image file not found at:\n  {arg}\n  {candidate}"
    )

# -------------------------------------------------
# PREPROCESSING (matches training: BGR -> resize -> /255)
# -------------------------------------------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)  # BGR (same as train.py)
    if img is None:
        raise ValueError(f"Could not read image (cv2.imread returned None): {img_path}")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)  # (1, 32, 32, 3)
    return img

# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict_single.py <image_path>")
        print("  python predict_single.py <test_index>")
        print("")
        print("Examples:")
        print("  python predict_single.py 0")
        print("  python predict_single.py \"Test/00001.png\"")
        sys.exit(1)

    raw_arg = sys.argv[1]

    try:
        img_path = resolve_image_path(raw_arg)
    except Exception as e:
        print(e)
        sys.exit(1)

    print(f"Using image path   : {img_path}")
    print(f"Loading model from : {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    print("Preprocessing image...")
    x = preprocess_image(img_path)

    print("Running prediction...")
    preds = model.predict(x)
    preds = preds[0]  # shape: (43,)

    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label = CLASS_NAMES.get(class_id, f"Class {class_id}")

    top3_indices = preds.argsort()[-3:][::-1]
    top3 = [(int(i), float(preds[i])) for i in top3_indices]

    print("\n=== Prediction Result ===")
    print(f"Predicted class ID : {class_id}")
    print(f"Label              : {label}")
    print(f"Confidence         : {confidence:.4f}")

    print("\nTop-3 predictions:")
    for cid, conf in top3:
        cname = CLASS_NAMES.get(cid, f"Class {cid}")
        print(f"  {cid:2d} | {conf:7.4f} | {cname}")

if __name__ == "__main__":
    main()
