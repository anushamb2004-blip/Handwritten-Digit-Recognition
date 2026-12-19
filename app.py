import os

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras

# set_page_config must be the first Streamlit command
st.set_page_config(
    page_title="Digit Lab",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# The model file sits in the same folder as app.py
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_cnn.keras")
CANVAS_SIZE = 280

# ---------- Soft glass theme (CSS) ----------
st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #312e81, #0e7490, #831843);
    background-size: 400% 400%;
    animation: drift 20s ease infinite;
}
@keyframes drift {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* hide Streamlit chrome: Deploy button, toolbar, rainbow bar, menu, footer */
[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stDeployButton"] {display: none;}
#MainMenu, footer {visibility: hidden;}

.stApp p, .stApp label, .stApp li {color: #e8edff;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: rgba(232,237,255,0.85);}
.block-container {max-width: 980px; padding-top: 2rem; padding-bottom: 3rem;}

/* header (emoji is kept OUTSIDE the gradient text, otherwise it turns into a flat silhouette) */
.hero {text-align: center; margin-bottom: 1.2rem;}
.hero h1 {font-size: 3rem; font-weight: 800; margin: 0; padding: 0; color: #e8edff;}
.hero .grad {
    background: linear-gradient(90deg, #67e8f9, #c4b5fd, #f9a8d4);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p {font-size: 1.1rem; opacity: 0.85; margin: 0.3rem 0 0.8rem 0;}
.chip {
    display: inline-block; padding: 4px 12px; margin: 2px 4px; border-radius: 999px;
    font-size: 0.8rem; color: #e8edff; background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.20); backdrop-filter: blur(8px);
}
.section {font-size: 1.15rem; font-weight: 700; margin: 0; color: #e8edff;}

/* the ONLY two glass cards (targeted by their keys).
   box-sizing fixes the overflow: Streamlit gives these blocks width:100%,
   so without border-box the padding pushes the button and caption out of the card. */
.st-key-pad_card, .st-key-ai_card {
    box-sizing: border-box;
    width: 100%;
    min-height: 500px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 22px;
    backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
    padding: 1.3rem;
}

/* make everything inside the cards fit INSIDE the padding (fixes the button/caption overflow) */
.st-key-pad_card > *, .st-key-ai_card > * {
    width: 100% !important; max-width: 100% !important; min-width: 0 !important;
    box-sizing: border-box;
}
.st-key-pad_card .stButton, .st-key-pad_card .stButton > button {
    width: 100% !important; max-width: 100% !important; box-sizing: border-box;
}

/* drawing pad: frame is exactly as wide as the canvas, centred, with a glow */
.st-key-pad_card iframe {
    display: block; margin: 0 auto;
    width: 280px !important; max-width: 100%;
    background: #000;
    border-radius: 16px;
    box-shadow: 0 0 30px rgba(103,232,249,0.25);
}

/* expanders */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 16px;
}

/* glowing ring */
.ring {
    width: 170px; height: 170px; border-radius: 50%; margin: 0.2rem auto 0.8rem auto;
    display: grid; place-items: center;
    background: conic-gradient(#22d3ee calc(var(--p) * 1%), rgba(255,255,255,0.12) 0);
    box-shadow: 0 0 40px rgba(34,211,238,0.35);
    animation: pop 0.5s ease;
}
.ring-in {
    width: 140px; height: 140px; border-radius: 50%; display: grid; place-items: center;
    background: rgba(11,16,32,0.88);
}
.big {
    font-size: 5.2rem; font-weight: 800; line-height: 1;
    background: linear-gradient(135deg, #67e8f9, #f0abfc);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
@keyframes pop {from {transform: scale(0.7); opacity: 0;} to {transform: scale(1); opacity: 1;}}
.verdict {text-align: center; font-size: 1.15rem; font-weight: 700; color: #e8edff;}
.conf {text-align: center; opacity: 0.8; margin-bottom: 0.8rem; color: #e8edff;}

/* probability bars */
.row {display: flex; align-items: center; gap: 8px; margin: 5px 0;}
.lbl {width: 18px; font-weight: 700; text-align: center; color: #e8edff;}
.track {flex: 1; height: 12px; border-radius: 999px; background: rgba(255,255,255,0.10); overflow: hidden;}
.fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #6366f1, #a78bfa);
    animation: grow 0.8s ease;
}
.fill.top {background: linear-gradient(90deg, #22d3ee, #f0abfc); box-shadow: 0 0 12px #22d3ee;}
@keyframes grow {from {width: 0;}}
.pct {width: 52px; text-align: right; font-size: 0.85rem; opacity: 0.85; color: #e8edff;}

.waiting {text-align: center; padding: 3rem 0.5rem;}
.waiting .emoji {font-size: 3.5rem; animation: float 2.5s ease-in-out infinite;}
@keyframes float {0%,100% {transform: translateY(0);} 50% {transform: translateY(-8px);}}

/* buttons */
.stButton > button {
    height: 3rem; font-size: 1.05rem; font-weight: 700; border-radius: 14px; color: #fff;
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.3);
    backdrop-filter: blur(10px); transition: all 0.2s ease;
}
.stButton > button:hover {
    background: rgba(255,255,255,0.22); border-color: #67e8f9;
    box-shadow: 0 0 18px rgba(103,232,249,0.5); color: #fff;
}

@media (max-width: 640px) {
    .hero h1 {font-size: 2.1rem;}
    .block-container {padding-left: 1rem; padding-right: 1rem;}
    .st-key-pad_card, .st-key-ai_card {padding: 1rem; min-height: 0;}
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the trained CNN once and reuse it."""
    return keras.models.load_model(MODEL_PATH)


def preprocess(image_data):
    """Turn the drawing (280 x 280 RGBA) into a (1, 28, 28, 1) array for the CNN.

    Follows the MNIST recipe: the digit is scaled to fit a 20 x 20 box and then
    placed so its centre of mass sits in the middle of the 28 x 28 image.

    Returns None if nothing was drawn, otherwise (model_input, preview_image).
    """
    # 1. Grayscale (white digit on black background, like MNIST)
    gray = Image.fromarray(image_data.astype("uint8")).convert("L")
    pixels = np.array(gray)

    # 2. Find where the digit is. If there are no bright pixels, the canvas is empty.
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

    # 5. Paste into the middle of a black 28 x 28 image
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - new_w) // 2, (28 - new_h) // 2))
    array = np.array(canvas, dtype="float32")

    # 6. Shift so the centre of mass is at the image centre (this is how MNIST was made).
    #    Matters a lot for digits like 1 and 7, where the bounding-box centre is off.
    total = array.sum()
    if total > 0:
        grid_y, grid_x = np.indices(array.shape)
        centre_y = (grid_y * array).sum() / total
        centre_x = (grid_x * array).sum() / total
        shift_y = int(np.clip(round(13.5 - centre_y), -4, 4))
        shift_x = int(np.clip(round(13.5 - centre_x), -4, 4))
        array = np.roll(array, (shift_y, shift_x), axis=(0, 1))

    final_image = Image.fromarray(array.astype("uint8"))

    # 7. Normalise to 0-1 and add batch and channel dimensions
    model_input = (array / 255.0).reshape(1, 28, 28, 1)
    return model_input, final_image


def clear_canvas():
    """Changing the canvas key makes Streamlit create a fresh, empty canvas."""
    st.session_state.canvas_key += 1


def verdict_text(confidence):
    if confidence >= 90:
        return "Easy one! 😎"
    if confidence >= 60:
        return "Pretty sure about this 👍"
    return "Hmm, tricky one 🤨"


def result_html(digit, confidence, probabilities):
    rows = []
    for d in range(10):
        p = float(probabilities[d]) * 100
        css = "fill top" if d == digit else "fill"
        rows.append(
            f'<div class="row"><span class="lbl">{d}</span>'
            f'<div class="track"><div class="{css}" style="width:{p:.1f}%"></div></div>'
            f'<span class="pct">{p:.1f}%</span></div>'
        )
    bars = "".join(rows)
    return (
        f'<div class="ring" style="--p:{confidence:.0f}"><div class="ring-in">'
        f'<div class="big">{digit}</div></div></div>'
        f'<div class="verdict">{verdict_text(confidence)}</div>'
        f'<div class="conf">Confidence: {confidence:.1f}%</div>'
        f"{bars}"
    )


if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

# ---------- Header ----------
st.markdown(
    """
<div class="hero">
<h1>🧠 <span class="grad">Digit Lab</span></h1>
<p>Draw a number. Watch the AI brain guess it live. 🔥</p>
<span class="chip">⚡ Live prediction</span>
<span class="chip">🧪 CNN model</span>
<span class="chip">🔢 Digits 0-9</span>
</div>
""",
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Model file 'mnist_cnn.keras' not found. Run train_model.py first.")
    st.stop()

try:
    model = load_model()
except Exception as err:  # corrupt file, version mismatch, etc.
    st.error(f"Could not load the model: {err}")
    st.stop()

# ---------- Two columns: pad on the left, AI answer on the right ----------
left, right = st.columns(2, gap="large")

with left:
    with st.container(key="pad_card"):
        st.markdown('<div class="section">✍️ Your drawing pad</div>', unsafe_allow_html=True)
        canvas_result = st_canvas(
            fill_color="#000000",
            stroke_width=20,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=CANVAS_SIZE,
            width=CANVAS_SIZE,
            drawing_mode="freedraw",
            display_toolbar=False,
            key=f"canvas_{st.session_state.canvas_key}",
        )
        st.button("🧹 Clear pad", on_click=clear_canvas, use_container_width=True)
        st.caption("Draw big, fill most of the pad, one digit only. The AI updates when you lift your finger.")

with right:
    with st.container(key="ai_card"):
        st.markdown('<div class="section">🤖 AI brain says</div>', unsafe_allow_html=True)

        result = None
        if canvas_result.image_data is not None:
            result = preprocess(canvas_result.image_data)

        if result is None:
            st.markdown(
                '<div class="waiting"><div class="emoji">✏️</div>'
                "<p><b>Waiting for your drawing...</b></p>"
                "<p>Draw any digit from 0 to 9 on the pad.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            model_input, processed_image = result
            # calling the model directly is faster than .predict() for a single image
            probabilities = model(model_input, training=False).numpy()[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit]) * 100

            st.markdown(
                result_html(predicted_digit, confidence, probabilities),
                unsafe_allow_html=True,
            )
            if confidence < 60:
                st.info("Try drawing bigger and clearer, with closed loops on 6, 8 and 9.")
            with st.expander("👀 What the AI actually saw (28 x 28)"):
                st.image(processed_image.resize((112, 112), Image.Resampling.NEAREST))

# ---------- Info ----------
with st.expander("ℹ️ How it works and limitations"):
    st.write(
        "A Convolutional Neural Network (CNN) trained on the MNIST dataset "
        "(70,000 handwritten digits) looks at your drawing and picks the most "
        "likely digit from 0 to 9."
    )
    st.write(
        "It reads **one digit at a time** and only knows digits. Letters or "
        "shapes will still be matched to the closest-looking digit, and a high "
        "confidence does not guarantee a correct answer."
    )
