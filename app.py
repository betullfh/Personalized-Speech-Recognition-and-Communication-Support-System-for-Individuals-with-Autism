import os
import numpy as np
import librosa
import joblib
import json

from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)

SAMPLE_RATE = 16000
N_MFCC = 20
THRESHOLD = 0.50
TOP_N = 3
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = joblib.load("speech_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

PROFILE_FILE = "profile.json"

def load_profile():
    if not os.path.exists(PROFILE_FILE):
        return {
            "ad_soyad": "(Ad Soyad)",
            "yas": "...",
            "yakin": "Ailesi",
            "telefon": "05xx xxx xx xx",
            "not": "Merhaba, ben (Ad). Otizmliyim ve konuşurken kelimeleri farklı telaffuz edebilirim."
        }

    with open(PROFILE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_profile(profile):
    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=4)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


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


def get_top_predictions(probs):
    sorted_indexes = np.argsort(probs)[::-1]
    top_indexes = sorted_indexes[:TOP_N]

    results = []

    for index in top_indexes:
        word = label_encoder.inverse_transform([index])[0]
        score = round(float(probs[index]) * 100, 2)

        results.append({
            "word": word,
            "score": score
        })

    return results


@app.route("/", methods=["GET", "POST"])
def index():
    profile = load_profile()
    prediction = None
    confidence = None
    suggestions = []
    error = None
    audio_file = None

    if request.method == "POST":
        
        if "save_profile" in request.form:
            profile = {
                    "ad_soyad": request.form.get("ad_soyad", ""),
                    "yas": request.form.get("yas", ""),
                    "yakin": request.form.get("yakin", ""),
                    "telefon": request.form.get("telefon", ""),
                    "not": request.form.get("not", "")
                }

            save_profile(profile)

        if "audio_file" not in request.files:
            error = "Ses dosyası seçilmedi."
        else:
            file = request.files["audio_file"]

            if file.filename == "":
                error = "Lütfen bir ses dosyası seçin."
            else:
                file_path = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(file_path)
                audio_file = file.filename

                try:
                    features = extract_features(file_path).reshape(1, -1)

                    probs = model.predict_proba(features)[0]
                    max_prob = float(np.max(probs))

                    top_predictions = get_top_predictions(probs)
                    best_prediction = top_predictions[0]

                    confidence = best_prediction["score"]
                    
                    suggestions = top_predictions
                    if max_prob < THRESHOLD:
                        prediction = "Tanımlanamadı"
                        
                    else:
                        prediction = best_prediction["word"]

                except Exception as e:
                    error = f"Ses dosyası işlenirken hata oluştu: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        suggestions=suggestions,
        error=error,
        profile=profile,
        audio_file=audio_file
    )

@app.route("/profile", methods=["GET", "POST"])
def profile_page():
    profile = load_profile()
    message = None

    if request.method == "POST":
        profile = {
            "ad_soyad": request.form.get("ad_soyad", ""),
            "yas": request.form.get("yas", ""),
            "yakin": request.form.get("yakin", ""),
            "telefon": request.form.get("telefon", ""),
            "not": request.form.get("not", "")
        }

        save_profile(profile)
        message = "Profil bilgileri kaydedildi."

    return render_template(
        "profile.html",
        profile=profile,
        message=message
    )
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)