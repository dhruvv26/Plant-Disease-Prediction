import streamlit as st
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image
import time
import os

# -------------------------
# Load Model & Class Indices
# -------------------------
model = load_model("plant_disease_prediction_model_new.h5")

with open("class_indices_new.json", "r") as f:
    class_indices = json.load(f)

# Convert keys to integers (if loaded as strings)
class_indices = {int(k): v for k, v in class_indices.items()}


# -------------------------
# Graph Class
# -------------------------
class Graph:

    def __init__(self):
        self.nodes = []

    def add_node(self, node):
        self.nodes.append(node)

    def visualize(self, current_index, highlight_index=None, center_text=None):

        num_classes = len(self.nodes)

        angles = np.linspace(0, 2 * np.pi, num_classes, endpoint=False).tolist()
        angles += angles[:1]

        values = [1] * (current_index + 1) + [0] * (num_classes - current_index - 1)
        values += [1]

        labels = self.nodes + [self.nodes[0]]

        plt.figure(figsize=(8,8))
        ax = plt.subplot(111, projection="polar")

        ax.fill(angles, values, alpha=0.25)

        for i in range(current_index + 1):

            color = "red" if i == highlight_index else "black"

            ax.text(
                angles[i],
                1.05,
                labels[i],
                ha="center",
                va="center",
                fontsize=9,
                color=color
            )

        if center_text:
            ax.text(
                0,
                0,
                center_text,
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold"
            )

        ax.set_title("Plant Disease Classes")
        ax.set_axis_off()


# -------------------------
# Streamlit UI
# -------------------------
st.title("🌿 Plant Disease Prediction")

st.write("Upload a leaf image to predict the disease.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize((224,224))

    img = np.array(img).astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    with st.spinner("Predicting..."):

        predictions = model.predict(img, verbose=0)

    predicted_index = int(np.argmax(predictions))

    predicted_name = class_indices[predicted_index]

    confidence = float(np.max(predictions)) * 100

    st.success(f"Prediction: {predicted_name}")

    st.write(f"Confidence: {confidence:.2f}%")

    st.subheader("Class Visualization")

    graph_placeholder = st.empty()

    graph = Graph()

    for cls in class_indices.values():
        graph.add_node(cls)

    for i in range(len(graph.nodes)):

        graph.visualize(i)

        graph_placeholder.pyplot(plt.gcf())

        plt.close()

        time.sleep(0.1)

    graph.visualize(
        len(graph.nodes)-1,
        highlight_index=predicted_index,
        center_text=f"{predicted_name}\n{confidence:.1f}%"
    )

    graph_placeholder.pyplot(plt.gcf())

    plt.close()

    st.subheader("Prediction Probabilities")

    for i, prob in enumerate(predictions[0]):

        st.progress(float(prob))

        st.write(f"{class_indices[i]} : {prob*100:.2f}%")