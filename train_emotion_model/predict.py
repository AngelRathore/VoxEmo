import librosa
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Load trained model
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

    # MFCC
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40), axis=1)

    # Chroma
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)

    # Mel spectrogram
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)

    # Spectral contrast
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)

    # Tonnetz
    tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr), axis=1)

    # Spectral flatness
    flatness = np.mean(librosa.feature.spectral_flatness(y=y))

    features = np.concatenate([mfcc, chroma, mel, contrast, tonnetz, [flatness]])

    return features.reshape(1,-1)

# Test audio
audio_file = "./dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-05-01-01-01-01.wav"

features = extract_features(audio_file)

# Apply scaler and PCA
features = scaler.transform(features)
features = pca.transform(features)

# Predict
prediction = model.predict(features)
emotion = emotions[np.argmax(prediction)]

print("Predicted Emotion:", emotion)