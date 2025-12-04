import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
# -------------------------------------------------
# CONFIG (path-safe version)
# -------------------------------------------------
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))      # .../Traffic Sign Analyser/src
BASE_DIR = os.path.dirname(THIS_DIR)                       # .../Traffic Sign Analyser
BASE_DATA_DIR = os.path.join(BASE_DIR, "Data")             # .../Traffic Sign Analyser/Data

TRAIN_CSV = os.path.join(BASE_DATA_DIR, "Train.csv")
TEST_CSV  = os.path.join(BASE_DATA_DIR, "Test.csv")

IMG_HEIGHT = 32
IMG_WIDTH = 32
NUM_CHANNELS = 3
NUM_CLASSES = 43


# -------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------
def load_data(csv_path):
    print("Reading CSV from:", csv_path)
    df = pd.read_csv(csv_path)
    print("CSV columns:", df.columns.tolist())
    images = []
    labels = []

    # Many GTSRB versions use 'Path' and 'ClassId'
    # If your CSV uses different names, change them here.
    for _, row in df.iterrows():
        # Image path is usually relative to the "Data" folder
        img_rel_path = row["Path"]       # <- change if needed
        label = row["ClassId"]           # <- change if needed

        img_path = os.path.join(BASE_DATA_DIR, img_rel_path)

        img = cv2.imread(img_path)
        if img is None:
            print("Could not read:", img_path)
            continue

        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        images.append(img)
        labels.append(label)

    images = np.array(images, dtype="float32")
    labels = np.array(labels, dtype="int32")
    return images, labels


print("Loading training data...")
x, y = load_data(TRAIN_CSV)
print("Loaded:", x.shape, y.shape)

# normalize
x = x / 255.0

# one-hot labels
y = to_categorical(y, NUM_CLASSES)

# train/val split
x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

print("Train:", x_train.shape, "Val:", x_val.shape)

# -------------------------------------------------
# 2. BUILD CNN
# -------------------------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(64, (3, 3), activation="relu"),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------------------------
# 3. DATA AUGMENTATION
# -------------------------------------------------
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

datagen.fit(x_train)

# -------------------------------------------------
# 4. TRAIN
# -------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 10   # you can bump to 15 later

history = model.fit(
    datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(x_val, y_val)
)

# -------------------------------------------------
# 5. SAVE MODEL
# -------------------------------------------------
os.makedirs(os.path.join("..", "models"), exist_ok=True)
model_path = os.path.join("..", "models", "traffic_sign_cnn.h5")
model.save(model_path)
print("Model saved to", model_path)
