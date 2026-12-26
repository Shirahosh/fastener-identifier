import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

INFO = {
    "bolt": "Threaded fastener, usually tightened with a nut to clamp parts.",
    "nut": "Internally threaded part that mates with a bolt.",
    "washer": "Flat ring that spreads the load under a bolt head or nut.",
    "pin": "Locating pin that positions parts accurately, for example in fixtures.",
}

@st.cache_resource
def load():
    return tf.keras.models.load_model("fastener_model.keras"), json.load(open("labels.json"))

st.title("Fastener Identifier")
st.write("Upload a photo of one bolt, nut, washer or locating pin on a plain background.")
file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])

if file:
    model, classes = load()
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(img, width=300)
    x = np.array(img.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
    probs = model.predict(x, verbose=0)[0]
    best = int(probs.argmax())
    name, conf = classes[best], float(probs[best])

    if conf < 0.80:
        st.warning("Not sure. Try a clearer photo with a plain background.")
    else:
        st.success(f"{name.title()} ({conf:.0%} confidence)")
        st.write(next((text for key, text in INFO.items() if key in name.lower()), ""))

    st.bar_chart({"probability": {c: float(p) for c, p in zip(classes, probs)}})

st.caption("Only knows four part types. Other objects will still be matched to one of them.")
