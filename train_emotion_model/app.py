import streamlit as st
import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model

# Load model
model = load_model("emotion_keras_model_22113034.h5", compile=False)

# Load scaler
with open("minmax_scaler_22113034.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load PCA
with open("pca_transform_22113034.pkl", "rb") as f:
    pca = pickle.load(f)

# Emotion labels
emotions = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']

def extract_features(file):
    y, sr = librosa.load(file, sr=22050)

    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40), axis=1)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
    tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr), axis=1)
    flatness = np.mean(librosa.feature.spectral_flatness(y=y))

    features = np.concatenate([mfcc, chroma, mel, contrast, tonnetz, [flatness]])

    return features.reshape(1,-1)

st.title("🎙 Speech Emotion Recognition")

audio_file = st.file_uploader("Upload a WAV file", type=["wav"])

if audio_file is not None:
    
    st.audio(audio_file)

    features = extract_features(audio_file)

    features = scaler.transform(features)
    features = pca.transform(features)

    prediction = model.predict(features)

    emotion = emotions[np.argmax(prediction)]

    st.success(f"Predicted Emotion: {emotion}")
    
    # ---- Emotion Probability Chart ----
    import pandas as pd

    prob = prediction[0]

    df = pd.DataFrame({
        "Emotion": emotions,
        "Probability": prob
    })

    st.bar_chart(df.set_index("Emotion"))