import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# Load model
MODEL_PATH = "multi_output_riken_model.h5"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
GENDERS = ["Male", "Female"]

st.markdown("""
<style>

body { background-color: #f5f7fa; }

.main-title {
    text-align: center;
    font-size: 40px;
    font-weight: 800;
    margin-top: -20px;
    margin-bottom: 10px;
}

.sub-text {
    text-align: center;
    font-size: 18px;
    opacity: 0.8;
}

.card {
    background: rgba(255, 255, 255, 0.8);
    border-radius: 15px;
    padding: 20px;
    margin-top: 20px;
    box-shadow: 0px 4px 16px rgba(0,0,0,0.1);
}

.pred-label {
    font-size: 22px;
    font-weight: 700;
    color: #333;
}

.pred-value {
    font-size: 26px;
    margin-top: -8px;
    color: #0d6efd;
    font-weight: 800;
}

.upload-box {
    border: 2px dashed #888;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    background: #fdfdfd;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------
def preprocess_image(img):
    img = cv2.resize(img, (48, 48))

    if img.shape[-1] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------
def predict(img):
    processed = preprocess_image(img)
    pred = model.predict(processed)

    emotion_pred = EMOTIONS[np.argmax(pred[0])]
    gender_pred = GENDERS[np.argmax(pred[1])]
    age_pred = int(pred[2][0][0])

    return emotion_pred, gender_pred, age_pred


st.markdown("<h1 class='main-title'>😷 Masked Face Emotion Detector</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-text'>Detect Emotion • Gender • Age using your face image or webcam</p>", unsafe_allow_html=True)

menu = st.sidebar.radio("📌 Select Input Mode", ["Image", "Video", "Webcam"])


if menu == "Image":
    st.markdown("<div class='upload-box'>📤 Upload a face image (JPG/PNG)</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        img = np.array(img)

        st.image(img, caption="Uploaded Image", width=350)

        emotion, gender, age = predict(img)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<p class='pred-label'>Emotion</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='pred-value'>{emotion}</p>", unsafe_allow_html=True)

        st.markdown("<p class='pred-label'>Gender</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='pred-value'>{gender}</p>", unsafe_allow_html=True)

        st.markdown("<p class='pred-label'>Estimated Age</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='pred-value'>{age}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


elif menu == "Video":
    uploaded_video = st.file_uploader("🎥 Upload a video", type=["mp4", "avi", "mov"])

    if uploaded_video:
        st.video(uploaded_video)

        temp_path = "temp_video.mp4"
        with open(temp_path, "wb") as f:
            f.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_path)
        stframe = st.empty()

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            face = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            emotion, gender, age = predict(face)

            cv2.putText(frame, f"{emotion}, {gender}, Age:{age}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            stframe.image(frame, channels="BGR")

        cap.release()


elif menu == "Webcam":
    run = st.checkbox("📸 Start Webcam")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            face = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            emotion, gender, age = predict(face)

            cv2.putText(frame, f"{emotion}, {gender}, Age:{age}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            stframe.image(frame, channels="BGR")

        cap.release()
