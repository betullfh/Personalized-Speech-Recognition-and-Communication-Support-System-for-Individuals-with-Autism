import os
import numpy as np
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = "dataset"
SAMPLE_RATE = 16000
N_MFCC = 20
RANDOM_STATE = 42

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)

    if len(audio) < 1000:
        raise ValueError("Ses dosyası çok kısa veya boş.")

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

def load_dataset(dataset_path):
    X = []
    y = []

    supported_ext = (".wav",)

    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        for file_name in os.listdir(label_path):
            if not file_name.lower().endswith(supported_ext):
                continue

            file_path = os.path.join(label_path, file_name)

            try:
                features = extract_features(file_path)
                X.append(features)
                y.append(label)
                print(f"OK: {file_path}")
            except Exception as e:
                print(f"HATA: {file_path} -> {e}")

    return np.array(X), np.array(y)

def main():
    X, y = load_dataset(DATASET_PATH)

    if len(X) == 0:
        print("Hiç veri okunamadı. Dataset klasörünü ve ses dosyalarını kontrol et.")
        return

    print("\nToplam örnek sayısı:", len(X))
    print("Sınıflar:", sorted(set(y)))

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
        )
    except ValueError:
        print("Uyarı: Stratify uygulanamadı. Normal bölme yapılıyor.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=RANDOM_STATE
        )

    model = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print("Confusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, "speech_model.pkl")
    joblib.dump(label_encoder, "label_encoder.pkl")

    print("\nModel kaydedildi:")
    print("speech_model.pkl")
    print("label_encoder.pkl")

if __name__ == "__main__":
    main()