import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="CNN Image Classifier",
    page_icon="🖼️",
    layout="wide"
)

# ======================================
# LOAD MODEL
# ======================================

model = tf.keras.models.load_model(
    "models/cnn_model.h5"
)

# ======================================
# CLASS NAMES
# ======================================

class_names = [

    "✈️ Airplane",
    "🚗 Automobile",
    "🐦 Bird",
    "🐱 Cat",
    "🦌 Deer",

    "🐶 Dog",
    "🐸 Frog",
    "🐴 Horse",
    "🚢 Ship",
    "🚚 Truck"

]

# ======================================
# TITLE
# ======================================

st.title(
    "🖼️ CIFAR-10 CNN Image Classifier"
)

st.markdown("""
### 🤖 Convolutional Neural Network

Predict one of the following classes:

✈️ Airplane | 🚗 Automobile | 🐦 Bird | 🐱 Cat | 🦌 Deer

🐶 Dog | 🐸 Frog | 🐴 Horse | 🚢 Ship | 🚚 Truck
""")

# ======================================
# FILE UPLOAD
# ======================================

uploaded_file = st.file_uploader(

    "📤 Upload an Image",

    type=["jpg", "jpeg", "png"]

)

# ======================================
# PREDICTION
# ======================================

if uploaded_file:

    image = Image.open(
        uploaded_file
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "🖼️ Uploaded Image"
        )

        st.image(
            image,
            width=300
        )

    # ==============================
    # PREPROCESS
    # ==============================

    resized = image.resize(
        (32, 32)
    )

    img_array = np.array(
        resized
    )

    # RGB check
    if img_array.shape[-1] == 4:

        img_array = img_array[:, :, :3]

    img_array = (
        img_array.astype("float32")
        / 255.0
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # ==============================
    # PREDICT
    # ==============================

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction
    )

    confidence = (
        np.max(prediction)
        * 100
    )

    with col2:

        st.subheader(
            "🎯 Prediction"
        )

        st.success(

            f"Predicted Class: "
            f"{class_names[predicted_class]}"

        )

        st.info(

            f"Confidence: "
            f"{confidence:.2f}%"

        )

        st.balloons()

    # ==============================
    # TOP 3 PREDICTIONS
    # ==============================

    st.subheader(
        "🏆 Top 3 Predictions"
    )

    top3 = np.argsort(
        prediction[0]
    )[-3:][::-1]

    for idx in top3:

        st.write(

            f"{class_names[idx]} : "
            f"{prediction[0][idx]*100:.2f}%"

        )

    # ==============================
    # PROBABILITY CHART
    # ==============================

    st.subheader(
        "📊 Prediction Probabilities"
    )

    fig, ax = plt.subplots(
        figsize=(6,3)
    )

    ax.bar(
        class_names,
        prediction[0]
    )

    plt.xticks(
        rotation=45
    )

    st.pyplot(fig)

# ======================================
# CIFAR INFO
# ======================================

st.markdown("---")

st.subheader(
    "📚 CIFAR-10 Classes"
)

cols = st.columns(5)

for i, cls in enumerate(class_names):

    cols[i % 5].markdown(
        f"**{cls}**"
    )

# ======================================
# MODEL INFO
# ======================================

st.markdown("---")

st.subheader(
    "🧠 CNN Architecture"
)

st.info("""
Conv2D (32 Filters)
⬇
BatchNormalization
⬇
MaxPooling2D
⬇
Dropout

⬇

Conv2D (64 Filters)
⬇
BatchNormalization
⬇
MaxPooling2D
⬇
Dropout

⬇

Flatten
⬇

Dense (512)
⬇

Dense (10 Softmax)
""")