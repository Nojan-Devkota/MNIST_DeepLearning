import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

import warnings
warnings.filterwarnings('ignore')

# Load the pre-trained CNN model
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('cnn_model.keras')

loaded_cnn_model = load_my_model()

def preprocess_image(image):
    # Convert to grayscale
    gray_image = image.convert('L')
    # Resize to 28x28 pixels
    resized_image = gray_image.resize((28, 28))
    # Convert to numpy array and normalize
    img_array = np.array(resized_image).astype('float32') / 255.0
    # Reshape for the model input (28, 28, 1)
    return img_array.reshape(1, 28, 28, 1)

st.title('MNIST Digit Recognizer')
st.write('Upload a grayscale image of a digit (0-9) and the model will predict it!')

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    processed_image = preprocess_image(image)
    prediction = loaded_cnn_model.predict(processed_image)
    predicted_digit = np.argmax(prediction)

    st.write(f"Prediction: {predicted_digit}")
    st.write(f"Confidence: {np.max(prediction)*100:.2f}%")
