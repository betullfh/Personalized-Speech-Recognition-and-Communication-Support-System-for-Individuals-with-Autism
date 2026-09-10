import sys
import numpy as np
import librosa
import joblib

SAMPLE_RATE = 16000
N_MFCC = 20

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1),
        np.mean(delta2, axis=1),
        np.std(delta2, axis=1),
    ])

    return features

def main():
    if len(sys.argv) < 2:
        print("Kullanım: python predict.py test.wav")
        return

    test_file = sys.argv[1]

    model = joblib.load("speech_model.pkl")
    label_encoder = joblib.load("label_encoder.pkl")

    features = extract_features(test_file).reshape(1, -1)
    pred = model.predict(features)[0]
    label = label_encoder.inverse_transform([pred])[0]

    print("Tahmin edilen kelime:", label)

if __name__ == "__main__":
    main()