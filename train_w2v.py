import joblib
import librosa
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from transformers import AutoFeatureExtractor, AutoModel

# Eski kodundaki fonksiyonlar aynen kullanılıyor
import train_model as eski

MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
LAYER = 12  # 8, 12, 16 değerlerini de deneyebilirsin

extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
w2v = AutoModel.from_pretrained(MODEL_NAME).eval()


def embedding(path):
    audio, _ = librosa.load(path, sr=16000, mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=30)  # sessizliği kırp
    x = extractor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        out = w2v(**x, output_hidden_states=True)
    return out.hidden_states[LAYER].mean(dim=1).squeeze(0).numpy()


def evaluate(name, model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(model, X, y, cv=cv)
    print(f"\n{name}")
    print(f"Accuracy: %{accuracy_score(y, pred) * 100:.2f}")
    print(f"F1:       %{f1_score(y, pred, average='macro') * 100:.2f}")
    return pred


def main():
    # 1) Eski yöntem: MFCC
    X_old, labels = eski.load_dataset(eski.DATASET_PATH)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    # 2) Yeni yöntem: wav2vec2 (aynı dosyalar, aynı sıra)
    original = eski.extract_features
    eski.extract_features = embedding
    X_new, labels_new = eski.load_dataset(eski.DATASET_PATH)
    eski.extract_features = original
    assert list(labels) == list(labels_new), "Bazı dosyalar okunamadı."

    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))

    evaluate("ESKİ: MFCC + Random Forest", rf, X_old, y)
    pred = evaluate("YENİ: wav2vec2 + Lojistik Regresyon", clf, X_new, y)
    print(classification_report(y, pred, target_names=encoder.classes_, zero_division=0))

    # Ayrı isimlerle kaydediliyor, mevcut uygulaman bozulmaz
    clf.fit(X_new, y)
    joblib.dump(clf, "speech_model_w2v.pkl")
    joblib.dump(encoder, "label_encoder_w2v.pkl")


if __name__ == "__main__":
    main()
