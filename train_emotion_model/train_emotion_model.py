
import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2, l1
from tensorflow.keras.callbacks import EarlyStopping
import pandas as pd


data_path = './dataset/'


parent_folders = ['Audio_Speech_Actors_01-24']


# Map RAVDESS emotion IDs to emotion labels
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def get_emotion_from_filename(filename):
    """
    Extracts emotion label from RAVDESS-style filename.
    Example filename: '03-01-05-02-02-02-12.wav'
    """
    try:
        parts = filename.split("-")
        if len(parts) >= 3:
            emotion_id = parts[2]
            return emotion_map.get(emotion_id, None)
        else:
            return None
    except Exception as e:
        print(f"⚠️ Error parsing filename {filename}: {e}")
        return None


import librosa
import numpy as np

def pitch_shift(y, sr, n_steps):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)

def time_stretch(y, rate):
    return librosa.effects.time_stretch(y, rate)


import librosa
import numpy as np

def extract_features(file_path, duration=3, sr=22050):
    """
    Extracts audio features from a .wav file for emotion classification.

    Parameters:
        file_path (str): Path to the WAV file.
        duration (int): Audio length to standardize in seconds.
        sr (int): Sampling rate.

    Returns:
        np.ndarray: 1D array of 194 extracted features, or None on failure.
    """
    try:
        # Load and trim/pad audio
        y, sr = librosa.load(file_path, sr=sr)
        desired_len = duration * sr
        if len(y) < desired_len:
            y = np.pad(y, (0, desired_len - len(y)))
        else:
            y = y[:desired_len]

        features = []

        # MFCC (40)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        features.extend(np.mean(mfcc, axis=1))

        # Chroma (12)
        stft = np.abs(librosa.stft(y))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        features.extend(np.mean(chroma, axis=1))

        # Mel Spectrogram (128)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        features.extend(np.mean(mel, axis=1))

        # Spectral Contrast (7)
        contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
        features.extend(np.mean(contrast, axis=1))

        # Tonnetz (6)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        features.extend(np.mean(tonnetz, axis=1))

        # Spectral Flatness (1)
        flatness = librosa.feature.spectral_flatness(y=y)
        features.append(np.mean(flatness))

        # Validate final feature length
        if len(features) != 194:
            print(f"⚠️ Feature length mismatch for {file_path}: got {len(features)}")
            return None

        return np.array(features, dtype=np.float32)

    except Exception as e:
        print(f"❌ Failed to extract features from {file_path}: {e}")
        return None


import os
import numpy as np
import librosa
from tqdm import tqdm

# Define dataset path
data_path = './dataset'

# Parent folders
parent_folders = ['Audio_Speech_Actors_01-24']

# Feature and label lists
X, y = [], []

# Count total files for accurate progress bar
total_files = 0
for parent in parent_folders:
    parent_path = os.path.join(data_path, parent)
    for actor_folder in os.listdir(parent_path):
        actor_path = os.path.join(parent_path, actor_folder)
        if os.path.isdir(actor_path):
            total_files += len([f for f in os.listdir(actor_path) if f.endswith('.wav')])

# Feature extraction with progress bar
print("🔍 Extracting features from audio files...")
with tqdm(total=total_files, desc="📦 Processing", unit="file") as pbar:
    for parent in parent_folders:
        parent_path = os.path.join(data_path, parent)
        for actor_folder in os.listdir(parent_path):
            actor_path = os.path.join(parent_path, actor_folder)
            if not os.path.isdir(actor_path):
                continue
            for file in os.listdir(actor_path):
                if file.endswith('.wav'):
                    full_path = os.path.join(actor_path, file)
                    emotion = get_emotion_from_filename(file)
                    features = extract_features(full_path)
                    if features is not None and emotion is not None:
                        X.append(features)
                        y.append(emotion)
                    pbar.update(1)

# Convert to arrays
X = np.array(X)
y = np.array(y)

# Final output summary
print("✅ Feature extraction complete!")
print("🎯 Total samples:", len(X))
print("📐 Feature shape:", X.shape)
print("🏷️ Labels shape:", y.shape)


X = np.array(X)
y = np.array(y)

print("✅ Feature shape:", X.shape)
print("✅ Label shape:", y.shape)

le = LabelEncoder()
y_encoded = le.fit_transform(y)


from sklearn.model_selection import train_test_split

X = np.array(X)
y = np.array(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print(X_train.shape)


pca = PCA(n_components=97, svd_solver='full')
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("✅ Final feature shape after PCA:", X_train_pca.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ⚖️ Compute class weights if needed (can be omitted after SMOTE)
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(class_weights))

# ✅ Callbacks
early_stop = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max', verbose=1)
lr_scheduler = ReduceLROnPlateau(monitor='val_accuracy', patience=5, factor=0.5, min_lr=1e-6, mode='max', verbose=1)
model_checkpoint = ModelCheckpoint('best_model_v3.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)

# ✅ Improved Architecture
model = Sequential([
    Dense(512, activation='relu', input_shape=(X_train_pca.shape[1],), kernel_initializer='he_uniform'),
    BatchNormalization(),
    Dropout(0.6),

    Dense(256, activation='relu', kernel_initializer='he_uniform'),
    BatchNormalization(),
    Dropout(0.4),

    Dense(128, activation='relu', kernel_initializer='he_uniform'),
    BatchNormalization(),
    Dropout(0.4),

    Dense(64, activation='relu', kernel_initializer='he_uniform'),
    Dropout(0.2),

    Dense(8, activation='softmax')
])


# ✅ Compile
model.compile(
    optimizer=AdamW(learning_rate=0.0005, weight_decay=5e-5),
    loss=SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# ✅ Train
history = model.fit(
    X_train_pca, y_train,
    validation_data=(X_test_pca, y_test),
    epochs=300,
    batch_size=32,
    verbose=1
)


from sklearn.metrics import classification_report, accuracy_score

# Get predictions
y_pred = model.predict(X_test_pca)
y_pred_labels = np.argmax(y_pred, axis=1)

# Convert integer labels to strings
target_names = [str(cls) for cls in le.classes_]

# Print the report
print(classification_report(y_test, y_pred_labels, target_names=target_names))
print(f"✅ Overall Test Accuracy: {accuracy_score(y_test, y_pred_labels):.4f}")

cm = confusion_matrix(y_test, y_pred_labels)

plt.figure(figsize=(8,6))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.title("Confusion Matrix - Emotion Classification")
plt.show()


print("✅ Model input shape:", model.input_shape)
print("✅ PCA components used:", X_train_pca.shape[1])


import pickle

# Assuming `pca` is your already fitted PCA object
with open('pca_transform_22113034.pkl', 'wb') as f:
    pickle.dump(pca, f)

print("✅ PCA saved to 'pca_transform.pkl'")

from tensorflow.keras.models import save_model

# Assuming scaler is already fitted, and model is already trained
# Save MinMaxScaler using pickle
with open('minmax_scaler_22113034.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save Keras model in HDF5 format
model = load_model("emotion_keras_model_22113034.h5", compile=False)

print("✅ Saved MinMaxScaler and Keras model.")


import pickle

# Load the scaler
with open("minmax_scaler_22113034.pkl", "rb") as f:
    scaler = pickle.load(f)

# Print the number of features it expects
print("✅ Scaler was trained on:", scaler.n_features_in_, "features")



