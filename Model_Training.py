import random
random.seed(0)

import numpy as np
np.random.seed(0)

import tensorflow as tf
tf.random.set_seed(0)

import time
import os
import json

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# -----------------------------
# Dataset Paths
# -----------------------------
base_dir = os.path.join("Dataset", "color")

print("Number of classes:", len(os.listdir(base_dir)))
print("First 5 classes:", os.listdir(base_dir)[:5])

grape_dir = os.path.join(base_dir, "Grape___healthy")

if os.path.exists(grape_dir):
    print("Number of grape images:", len(os.listdir(grape_dir)))
    print("First 5 grape images:", os.listdir(grape_dir)[:5])

# -----------------------------
# Display Sample Image
# -----------------------------
sample_image = os.path.join(
    base_dir,
    "Apple___Cedar_apple_rust",
    "0ce943e7-3fed-41cb-8430-0e0f54ff2bc4___FREC_C.Rust 0014.JPG"
)

if os.path.exists(sample_image):
    img = mpimg.imread(sample_image)

    print("Image Shape:", img.shape)

    plt.imshow(img)
    plt.axis("off")
    plt.show()

else:
    print("Sample image not found.")

# -----------------------------
# Image Parameters
# -----------------------------
img_size = 224
batch_size = 32

data_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_generator = data_gen.flow_from_directory(
    base_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="training",
    class_mode="categorical"
)

validation_generator = data_gen.flow_from_directory(
    base_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="validation",
    class_mode="categorical"
)

# -----------------------------
# CNN Model
# -----------------------------
model = models.Sequential([
    layers.Input(shape=(img_size, img_size, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),

    layers.Dense(train_generator.num_classes, activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Train Model
# -----------------------------
start_time = time.time()

history = model.fit(
    train_generator,
    epochs=5,
    validation_data=validation_generator
)

end_time = time.time()

print(f"\nTraining completed in {end_time - start_time:.2f} seconds")

# -----------------------------
# Save Model
# -----------------------------
model.save("plant_disease_prediction_model_new.h5")

print("Model saved successfully.")

# -----------------------------
# Save Training History
# -----------------------------
history_data = {
    "history": history.history,
    "base_dir": base_dir,
    "img_size": img_size,
    "batch_size": batch_size
}

with open("training_history_new.json", "w") as f:
    json.dump(history_data, f)

print("Training history saved.")

# -----------------------------
# Save Class Indices
# -----------------------------
with open("class_indices_new.json", "w") as f:
    json.dump(train_generator.class_indices, f)

print("Class indices saved.")