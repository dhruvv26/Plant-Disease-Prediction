import random
random.seed(0)

import numpy as np
np.random.seed(0)

import tensorflow as tf
tf.random.set_seed(0)

import os
import json
from PIL import Image
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

# -------------------------------
# Load Training History
# -------------------------------
with open("training_history_new.json", "r") as f:
    data = json.load(f)

history = data["history"]
base_dir = data["base_dir"]
img_size = data["img_size"]
batch_size = data["batch_size"]

# -------------------------------
# Image Generator
# -------------------------------
data_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_generator = data_gen.flow_from_directory(
    base_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="training",
    class_mode="categorical",
    shuffle=False
)

validation_generator = data_gen.flow_from_directory(
    base_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="validation",
    class_mode="categorical",
    shuffle=False
)

# -------------------------------
# Load Trained Model
# -------------------------------
model = load_model("plant_disease_prediction_model_new.h5")

print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(validation_generator)

print(f"Validation Accuracy : {accuracy*100:.2f}%")
print(f"Validation Loss     : {loss:.4f}")

# -------------------------------
# Accuracy Graph
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# Loss Graph
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# Save Class Indices
# -------------------------------
class_indices = {v: k for k, v in train_generator.class_indices.items()}

with open("class_indices_new.json", "w") as f:
    json.dump(class_indices, f)

print("\nClass indices saved.\n")

# -------------------------------
# Predict One Sample Image
# -------------------------------
sample_image = os.path.join(
    base_dir,
    "Corn_(maize)___healthy",
    "0a5cb475-a6e8-4233-b251-bc5165868730___R.S_HL 7978 copy.jpg"
)

def preprocess_image(image_path):

    img = Image.open(image_path)

    img = img.resize((img_size, img_size))

    img = np.array(img)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    return img


if os.path.exists(sample_image):

    prediction = model.predict(preprocess_image(sample_image))

    predicted_class = class_indices[np.argmax(prediction)]

    print("Predicted Class :", predicted_class)

else:

    print("Sample image not found.")

# -------------------------------
# Precision Recall F1 Score
# -------------------------------
validation_generator.reset()

predictions = model.predict(validation_generator)

y_pred = np.argmax(predictions, axis=1)

y_true = validation_generator.classes

precision = precision_score(y_true, y_pred, average="weighted")
recall = recall_score(y_true, y_pred, average="weighted")
f1 = f1_score(y_true, y_pred, average="weighted")

print("\nPrecision :", precision)
print("Recall    :", recall)
print("F1 Score  :", f1)

# -------------------------------
# Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(15,12))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=train_generator.class_indices.keys(),
    yticklabels=train_generator.class_indices.keys()
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.show()

print("\nModel Evaluation Completed Successfully.")