import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

# ------------------------------
# CONFIG
# ------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_sign_cnn.h5")
TEST_CSV = os.path.join(DATA_DIR, "Test.csv")

IMG_SIZE = 32
NUM_CLASSES = 43


# ------------------------------
# LOAD IMAGES SAME WAY AS TRAINING
# ------------------------------
def load_test_images(df, base_path):
    images = []
    labels = []
    for _, row in df.iterrows():
        img_path = os.path.join(base_path, row["Path"])
        img = cv2.imread(img_path)
        if img is None:
            print("Could not read:", img_path)
            continue

        # MUST match training preprocessing exactly
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0

        images.append(img)
        labels.append(row["ClassId"])

    return np.array(images), np.array(labels)


# ------------------------------
# MAIN FUNCTION
# ------------------------------
def main():

    print("Loading Test CSV:", TEST_CSV)
    df_test = pd.read_csv(TEST_CSV)

    X_test, y_test = load_test_images(df_test, DATA_DIR)
    print("Test data:", X_test.shape, y_test.shape)

    # Load trained model
    print("Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH)

    # Predict
    print("Predicting on test set...")
    y_probs = model.predict(X_test, batch_size=64)
    y_pred = np.argmax(y_probs, axis=1)

    # ---------------------------
    # CLASSIFICATION REPORT
    # ---------------------------
    print("\n======================================")
    print("CLASSIFICATION REPORT")
    print("======================================")
    print(classification_report(y_test, y_pred, digits=4))

    # ---------------------------
    # CONFUSION MATRIX
    # ---------------------------
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (GTSRB Test Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()
    plt.tight_layout()

    # Save confusion matrix image
    out_path = os.path.join(BASE_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=200)
    print(f"Confusion matrix saved to: {out_path}")


if __name__ == "__main__":
    main()
