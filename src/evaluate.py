import os
import numpy as np
import pandas as pd
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_sign_cnn.h5")
TEST_CSV = os.path.join(DATA_DIR, "Test.csv")  # adjust name if needed

IMG_SIZE = 32

def load_images_from_df(df, base_path):
    images = []
    labels = []
    for _, row in df.iterrows():
        img_path = os.path.join(base_path, row["Path"])
        img = cv2.imread(img_path)
        if img is None:
            print("Could not read:", img_path)
            continue
        # IMPORTANT: training used BGR directly (no cvtColor),
        # so we keep it the same here.
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32")
        images.append(img)
        labels.append(row["ClassId"])
    return np.array(images), np.array(labels)

print("Loading test data...")
df_test = pd.read_csv(TEST_CSV)
X_test, y_test = load_images_from_df(df_test, DATA_DIR)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
print("Unique labels in test:", np.unique(y_test))
print("Min label:", np.min(y_test), "Max label:", np.max(y_test))

X_test = X_test.astype("float32") / 255.0
num_classes = len(np.unique(y_test))
y_test_cat = to_categorical(y_test, num_classes=num_classes)

print("Loading model...")
model = load_model(MODEL_PATH)

# small debug block (optional)
preds = model.predict(X_test[:100])
pred_classes = np.argmax(preds, axis=1)

print("First 20 true labels:   ", y_test[:20])
print("First 20 pred labels:   ", pred_classes[:20])
print("Pred class distribution (first 100):",
      np.unique(pred_classes, return_counts=True))

print("Evaluating on test data...")
loss, acc = model.evaluate(X_test, y_test_cat, verbose=1)
print(f"Test accuracy: {acc:.4f}")
print(f"Test loss: {loss:.4f}")
