# --------------------------------------------------------------------
# dog_classification

import numpy as np
import pandas as pd
import streamlit as st
from   pathlib import Path
from   PIL import Image, ImageFont, ImageDraw
from   tensorflow.keras.applications import ConvNeXtTiny 

IMG_SIZE = 224
VON, BIS = 151, 268

st.set_page_config(page_title="Hunderasse erkennen", page_icon="🐶")
st.title("🐶 Welche Hunderasse ist das?")

@st.cache_resource
def load_model():
    return ConvNeXtTiny(include_top=True, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3),)

@st.cache_data
def load_dogs_dict(): return pd.read_excel('DogsDict_DE.xlsx')

model    = load_model()
DogsDict = load_dogs_dict()

def predict_dog_breed(model, img):
    """img: PIL.Image -> relative Wahrscheinlichkeiten der Klassen 151-283"""
    resized = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)

    prediction = model.predict(x, verbose=0)[0][VON:BIS + 1]

    total = prediction.sum()
    if total > 0: prediction = prediction / total
    return prediction

def result_text(prediction, topx=5):
    arglist = prediction.argsort()[::-1][:topx]

    lines = ["Wahrscheinlichste Rasse:"]
    lines.append(str.capitalize(DogsDict.iloc[arglist[0]]["Name"]))
    lines.append("=" * 20)
    for i in arglist:
        name = str.capitalize(DogsDict.iloc[i]["Name"])
        percent = f"{prediction[i] * 100:.1f}".replace(".", ",")
        lines.append(f"{name} mit {percent}%")
    return "\n".join(lines)

def get_font(size):
    for name in ("LiberationSans-Regular.ttf", "DejaVuSans.ttf"):
        try:             return ImageFont.truetype(font=name, size=size)
        except OSError:  continue
    return ImageFont.load_default(size=size)

def draw_result_text(img, text, font, pos=(10, 10), padding=10):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bbox = draw.multiline_textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = pos

    draw.rectangle(
        [x - padding, y - padding, x + text_w + padding, y + text_h + padding],
        fill=(200, 200, 200, 200), )
    draw.multiline_text(
        (x - bbox[0], y - bbox[1]), text, font=font, fill=(0, 0, 0, 255) )
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

# --- Bild auswählen: hochladen oder direkt fotografieren ---

if "active_source" not in st.session_state: st.session_state.active_source = None

def mark_upload():
    st.session_state.active_source = "upload"
def mark_camera():
    st.session_state.active_source = "camera"

tab_upload, tab_camera = st.tabs(["📁 Bild auswählen", "📷 Foto machen"])

with tab_upload:
    uploaded = st.file_uploader("Bild hierher ziehen oder antippen", type=["jpg", "jpeg", "png", "bmp", "webp"], key="uploader", on_change=mark_upload,)

with tab_camera:
    camera_photo = st.camera_input("Foto aufnehmen", key="camera", on_change=mark_camera, )

# Die zuletzt benutzte Quelle gewinnt
if st.session_state.active_source == "camera": source = camera_photo
else:                                          source = uploaded

if source is not None:
    img = Image.open(source).convert("RGB")

    with st.spinner("Analysiere ..."):
        prediction = predict_dog_breed(model, img)
        text = result_text(prediction)

    size = max(14, int(min(img.size) / 40))
    result_img = draw_result_text(img, text, get_font(size))
    st.image(result_img, caption="Ergebnis", use_container_width=True)
    st.text(text)
else:
    st.info("Bitte ein Bild auswählen oder ein Foto machen.")