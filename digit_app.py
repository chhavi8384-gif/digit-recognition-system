import streamlit as st
from tensorflow import keras
import numpy as np
from PIL import Image

# Load trained model
model = keras.models.load_model("digit_cnn_model.h5")

st.title("🖊️ Handwritten Digit Recognition")
st.write("Upload an image of a digit (0–9) and the model will predict it.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("L")  # convert to grayscale
    st.image(image, caption="Uploaded Image", width="stretch")

    # Preprocess image
    img = image.resize((28, 28))        # resize to 28x28
    img_array = np.array(img) / 255.0   # normalize
    img_array = img_array.reshape(1, 28, 28, 1)

    # Predict
    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)

    st.write(f"### ✅ Predicted Digit: {predicted_digit}")

    # Show confidence scores
    st.write("### 🔎 Confidence Scores")
    st.bar_chart(prediction[0])
