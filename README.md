# 🎙 Speech Emotion Recognition Web App

A deep learning based **Speech Emotion Recognition (SER)** system that predicts human emotions from speech audio using acoustic features and a neural network model.

The project uses **Librosa for feature extraction**, **PCA for dimensionality reduction**, **MinMax scaling**, and a **Keras neural network model** for classification.
A **Streamlit web interface** allows users to upload a `.wav` audio file and visualize predicted emotions with probability distribution.

---

# 📌 Features

* Upload `.wav` audio files
* Extract advanced audio features using **Librosa**
* Apply **MinMax scaling + PCA transformation**
* Predict emotions using a **Keras Deep Learning model**
* Display prediction results with **probability distribution chart**
* Clean **Streamlit UI with background styling**

---

# 🧠 Emotions Detected

The model predicts the following **8 emotions**:

* Angry
* Calm
* Disgust
* Fearful
* Happy
* Neutral
* Sad
* Surprised

---

# 📂 Project Structure

```
Speech_Emotion_detection
│
├── dataset/                    # RAVDESS dataset
│   ├── Actor_01
│   ├── Actor_02
│   └── ...
│
├── MODEL/
│   ├── emotion_keras_model_22113034.h5
│   ├── minmax_scaler_22113034.pkl
│   └── pca_transform_22113034.pkl
│
├── UI/
│   ├── streamlit_app.py       # Main Streamlit web app
│   ├── emotion_keras_model_22113034.h5
│   ├── minmax_scaler_22113034.pkl
│   └── pca_transform_22113034.pkl
│
├── train_emotion_model.py     # Model training script
├── predict.py                 # Prediction script
├── app.py                     # Alternative Streamlit UI
├── test.wav                   # Example test audio
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

The model is trained using the **RAVDESS Emotional Speech Dataset**.

Download it from:

https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio

After downloading, extract it into the project directory:

```
Speech_Emotion_detection/
│
├── dataset/
│   ├── Actor_01
│   ├── Actor_02
│   └── Actor_24
```

---

# ⚙️ How the System Works

1. Upload audio file
2. Extract audio features using **Librosa**

   * MFCC
   * Chroma
   * Mel Spectrogram
   * Spectral Contrast
   * Tonnetz
   * Spectral Flatness
3. Apply **MinMax scaling**
4. Apply **PCA dimensionality reduction**
5. Feed features into **Keras neural network**
6. Predict emotion class

---

# 💻 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Speech_Emotion_detection.git
cd Speech_Emotion_detection
```

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate environment:

Mac / Linux

```bash
source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For Mac (Apple Silicon) install TensorFlow:

```bash
pip install tensorflow-macos tensorflow-metal
```

---

# 🚀 Run the Project Locally

Navigate to the UI folder:

```bash
cd UI
```

Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

The application will start at:

```
http://localhost:8501
```

Upload a `.wav` file to see the predicted emotion.

---

# 🧪 Example Usage

1. Open the web interface
2. Upload a `.wav` audio file
3. The system will:

   * extract features
   * run the trained model
   * display predicted emotion
   * show probability distribution chart

---

# 🛠 Technologies Used

* Python
* Streamlit
* TensorFlow / Keras
* Librosa
* Scikit-learn
* NumPy
* Pandas

---

# 📈 Future Improvements

* Real-time microphone emotion detection
* Support for longer audio clips
* Deploy on cloud (Streamlit Cloud / HuggingFace Spaces)
* Improve model accuracy with CNN/LSTM architectures
* Add multilingual speech emotion detection

---

# 👨‍💻 Author

Angel Rathore

---

# ⭐ If you found this project useful

Give it a star on GitHub ⭐
