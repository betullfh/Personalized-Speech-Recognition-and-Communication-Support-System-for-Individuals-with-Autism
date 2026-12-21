
import sys
import numpy as np
import librosa
import joblib

SAMPLE_RATE = 16000
N_MFCC = 20
TOP_N = 3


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


def main():
    if len(sys.argv) < 2:
        print("Kullanım: python predict.py test.wav")
        return

    test_file = sys.argv[1]

    try:
        # Eğitilmiş model ve kelime kodlayıcısını yükle
        model = joblib.load("speech_model.pkl")
        label_encoder = joblib.load("label_encoder.pkl")

        # Ses dosyasından özellikleri çıkar
        features = extract_features(test_file).reshape(1, -1)

        # Modelin sınıf olasılıklarını hesapla
        probabilities = model.predict_proba(features)[0]

        # En yüksek olasılığa sahip tahminleri sırala
        top_indices = np.argsort(probabilities)[::-1][:TOP_N]

        # En yüksek tahmini belirle
        best_index = top_indices[0]
        predicted_class = model.classes_[best_index]

        predicted_label = label_encoder.inverse_transform(
            [predicted_class]
        )[0]

        confidence = probabilities[best_index] * 100

        # Tahmin sonuçlarını yazdır
        print("\n" + "=" * 35)
        print("       SES TAHMİN SONUCU")
        print("=" * 35)

        print(f"\nTahmin edilen kelime: {predicted_label}")
        print(f"Tahmin olasılığı: %{confidence:.2f}")

        print("\nAlternatif tahminler:")
        print("-" * 35)

        for rank, index in enumerate(top_indices, start=1):
            class_index = model.classes_[index]

            label = label_encoder.inverse_transform(
                [class_index]
            )[0]

            probability = probabilities[index] * 100

            print(
                f"{rank}. {label}: %{probability:.2f}"
            )

        print("\n" + "=" * 35)

    except FileNotFoundError as e:
        print("Model dosyası bulunamadı:", e)

    except Exception as e:
        print("Tahmin sırasında hata oluştu:", e)


if __name__ == "__main__":
    main()
