
import os
import shutil
import numpy as np
import librosa
import joblib
import pandas as pd

from datetime import datetime
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

DATASET_PATH = "dataset"
SAMPLE_RATE = 16000
N_MFCC = 20
RANDOM_STATE = 42
N_SPLITS = 5


def extract_features(file_path):
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) < 1000:
        raise ValueError("Ses dosyası çok kısa veya boş.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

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

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset klasörü bulunamadı: {dataset_path}"
        )

    supported_ext = (".wav",)

    for label in sorted(os.listdir(dataset_path)):
        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        for file_name in sorted(os.listdir(label_path)):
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
    print("Ses verileri yükleniyor...\n")

    X, y = load_dataset(DATASET_PATH)

    if len(X) == 0:
        print("Hiç veri okunamadı. Dataset klasörünü kontrol et.")
        return

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    class_counts = np.bincount(y_encoded)

    print("\nToplam örnek sayısı:", len(X))
    print("Toplam kelime sınıfı:", len(label_encoder.classes_))

    print("\nKelime başına kayıt sayısı:")
    for label, count in zip(
        label_encoder.classes_,
        class_counts
    ):
        print(f"{label}: {count}")

    if np.min(class_counts) < N_SPLITS:
        print(
            "\nHATA: 5 katlı doğrulama için "
            "her kelimede en az 5 kayıt bulunmalı."
        )
        return

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\n5 katlı çapraz doğrulama başlıyor...")

    y_pred = cross_val_predict(
        model,
        X,
        y_encoded,
        cv=cv,
        n_jobs=-1
    )

    accuracy = accuracy_score(y_encoded, y_pred)
    precision = precision_score(
        y_encoded,
        y_pred,
        average="macro",
        zero_division=0
    )
    recall = recall_score(
        y_encoded,
        y_pred,
        average="macro",
        zero_division=0
    )
    f1 = f1_score(
        y_encoded,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 55)
    print("ÇAPRAZ DOĞRULAMA SONUÇLARI")
    print("=" * 55)

    print(f"Accuracy:  %{accuracy * 100:.2f}")
    print(f"Precision: %{precision * 100:.2f}")
    print(f"Recall:    %{recall * 100:.2f}")
    print(f"F1-Score:  %{f1 * 100:.2f}")

    print("\nKELİME BAZLI SINIFLANDIRMA RAPORU")
    print("-" * 55)

    print(
        classification_report(
            y_encoded,
            y_pred,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print("-" * 55)

    matrix = confusion_matrix(
        y_encoded,
        y_pred,
        labels=np.arange(len(label_encoder.classes_))
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )

    print(matrix_df.to_string())

    # Mevcut modellerin yedeğini al.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for file_name in ["speech_model.pkl", "label_encoder.pkl"]:
        if os.path.exists(file_name):
            backup_name = f"{file_name}.{timestamp}.bak"
            shutil.copy2(file_name, backup_name)
            print(f"\nYedek oluşturuldu: {backup_name}")

    # Nihai modeli tüm veri setiyle eğit.
    print("\nNihai model tüm ses kayıtlarıyla eğitiliyor...")

    final_model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    final_model.fit(X, y_encoded)

    joblib.dump(final_model, "speech_model.pkl")
    joblib.dump(label_encoder, "label_encoder.pkl")

    print("\n" + "=" * 55)
    print("EĞİTİM TAMAMLANDI")
    print("=" * 55)

    print("Toplam eğitim kaydı:", len(X))
    print("Kelime sınıfı:", len(label_encoder.classes_))
    print("Model: speech_model.pkl")
    print("Etiketleyici: label_encoder.pkl")


if __name__ == "__main__":
    main()
