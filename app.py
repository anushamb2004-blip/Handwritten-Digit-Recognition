import os

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras

# The model file sits in the same folder as app.py
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_cnn.keras")
CANVAS_SIZE = 280


@st.cache_resource
def load_model():
    """Load the trained CNN once and reuse it."""
    return keras.models.load_model(MODEL_PATH)


def preprocess(image_data):
    """Turn the drawing (280 x 280 RGBA) into a (1, 28, 28, 1) array for the CNN.

    Returns None if nothing was drawn.
    """
    # 1. Convert to grayscale (white digit on black background, like MNIST)
    gray = Image.fromarray(image_data.astype("uint8")).convert("L")
    pixels = np.array(gray)

    # 2. Find where the digit is. If no bright pixels, the canvas is empty.
    ys, xs = np.where(pixels > 30)
    if len(xs) == 0:
        return None

    # 3. Crop tightly around the digit
    digit = gray.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    # 4. Resize so the longest side is 20 pixels (keeps the shape)
    width, height = digit.size
    scale = 20.0 / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    digit = digit.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 5. Paste it in the centre of a black 28 x 28 image (MNIST style)
    final_image = Image.new("L", (28, 28), 0)
    final_image.paste(digit, ((28 - new_w) // 2, (28 - new_h) // 2))

    # 6. Normalise to 0-1 and add batch and channel dimensions
    array = np.array(final_image).astype("float32") / 255.0
    return array.reshape(1, 28, 28, 1), final_image


def clear_canvas():
    """Changing the canvas key makes Streamlit create a fresh, empty canvas."""
    st.session_state.canvas_key += 1


st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✏️")
st.title(" Handwritten Digit Recognition")
st.write("Draw one digit (0-9) in the box, then click **Predict**.")

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if not os.path.exists(MODEL_PATH):
    st.error("Model file 'mnist_cnn.keras' not found. Run train_model.py first.")
    st.stop()

model = load_model()

canvas_result = st_canvas(
    fill_color="#000000",
    stroke_width=20,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=CANVAS_SIZE,
    width=CANVAS_SIZE,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}",
)

col1, col2 = st.columns(2)
predict_clicked = col1.button("Predict", type="primary", use_container_width=True)
col2.button("Clear", on_click=clear_canvas, use_container_width=True)

if predict_clicked:
    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")
    else:
        result = preprocess(canvas_result.image_data)
        if result is None:
            st.warning("The canvas is empty. Please draw a digit first.")
        else:
            model_input, processed_image = result
            probabilities = model.predict(model_input, verbose=0)[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit]) * 100

            st.success(f"Predicted digit: {predicted_digit}")
            st.write(f"Confidence: {confidence:.2f}%")
            if confidence < 60:
                st.info("The model is not very sure. Try drawing the digit larger and clearer.")

            top3 = np.argsort(probabilities)[::-1][:3]
            st.write("Top 3 guesses:")
            for digit in top3:
                st.write(f"- {int(digit)}: {probabilities[digit] * 100:.2f}%")

            st.write("What the model actually saw (28 x 28):")
            st.image(processed_image.resize((112, 112), Image.Resampling.NEAREST))