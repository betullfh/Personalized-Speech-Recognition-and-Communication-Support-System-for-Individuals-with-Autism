import os
import uuid
import json
import numpy as np
import librosa
import joblib

from datetime import datetime
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    redirect,
    url_for,
    jsonify
)

app = Flask(__name__)

# -----------------------------
# GENEL AYARLAR
# -----------------------------

SAMPLE_RATE = 16000
N_MFCC = 20
THRESHOLD = 0.50
TOP_N = 3

UPLOAD_FOLDER = "uploads"
RECORDINGS_FOLDER = "saved_recordings"

HISTORY_FILE = "history.json"
PROFILE_FILE = "profile.json"
WORD_DATA_FILE = "word_data.json"
RECORDING_METADATA_FILE = "recordings.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RECORDINGS_FOLDER, exist_ok=True)

model = joblib.load("speech_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")


# -----------------------------
# KİŞİSEL PROFİL İŞLEMLERİ
# -----------------------------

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


# -----------------------------
# KELİME VERİLERİ
# -----------------------------

def load_word_data():

    if not os.path.exists(WORD_DATA_FILE):
        return {}

    with open(WORD_DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def write_word_data(data):

    with open(WORD_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


# -----------------------------
# SES DOSYASI İŞLEMLERİ
# -----------------------------

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/recordings/<filename>")
def saved_recording(filename):

    return send_from_directory(RECORDINGS_FOLDER, filename)



@app.route("/saved-recordings")
def saved_recordings():

    recordings = []
    metadata = load_recording_metadata()

    os.makedirs(RECORDINGS_FOLDER, exist_ok=True)

    for filename in os.listdir(RECORDINGS_FOLDER):

        file_path = os.path.join(RECORDINGS_FOLDER, filename)

        if os.path.isfile(file_path):

            file_time = os.path.getmtime(file_path)

            recordings.append({
                "filename": filename,
                "name": metadata.get(filename, {}).get("name", filename),
                "date": datetime.fromtimestamp(file_time).strftime("%d.%m.%Y %H:%M"),
                "size": round(os.path.getsize(file_path) / 1024, 2)
            })

    recordings.sort(
        key=lambda item: item["date"],
        reverse=True
    )

    
    return render_template(
        "saved_recordings.html",
        recordings=recordings,
        active_page="recordings"
    )


def get_saved_recordings():

    recordings = []
    metadata = load_recording_metadata()

    os.makedirs(RECORDINGS_FOLDER, exist_ok=True)

    for filename in os.listdir(RECORDINGS_FOLDER):

        file_path = os.path.join(RECORDINGS_FOLDER, filename)

        if os.path.isfile(file_path):

            file_time = os.path.getmtime(file_path)

            recordings.append({
                "filename": filename,
                "name": metadata.get(filename, {}).get("name", filename),
                "date": datetime.fromtimestamp(file_time).strftime("%d.%m.%Y %H:%M"),
                "timestamp": file_time
            })

    recordings.sort(
        key=lambda item: item["timestamp"],
        reverse=True
    )

    return recordings

@app.route("/delete-recording/<filename>", methods=["POST"])
def delete_recording(filename):

    filename = os.path.basename(filename)

    file_path = os.path.join(RECORDINGS_FOLDER, filename)

    if os.path.isfile(file_path):
        os.remove(file_path)

    metadata = load_recording_metadata()

    if filename in metadata:
        del metadata[filename]
        save_recording_metadata(metadata)

    return redirect(url_for("saved_recordings"))


# -----------------------------
# KAYIT İSİMLERİ
# -----------------------------

def load_recording_metadata():

    if not os.path.exists(RECORDING_METADATA_FILE):
        return {}

    with open(RECORDING_METADATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_recording_metadata(data):

    with open(RECORDING_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
# -----------------------------
# TAHMİN GEÇMİŞİ İŞLEMLERİ
# -----------------------------

def load_history():

    if not os.path.exists(HISTORY_FILE):
        return []

    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_history(history):

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)


# -----------------------------
# SES ÖZELLİKLERİNİ ÇIKAR
# -----------------------------

def extract_features(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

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


# -----------------------------
# TAHMİN İŞLEMLERİ
# -----------------------------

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


# -----------------------------
# ANA SAYFA
# -----------------------------


@app.route("/", methods=["GET", "POST"])
def index():

    profile = load_profile()
    word_data = load_word_data()
    saved_recordings_list = get_saved_recordings()

    prediction = None
    confidence = None
    suggestions = []
    context_suggestions = []
    error = None
    audio_file = None
    personal_note = ""

    if request.method == "POST":

        saved_audio_filename = request.form.get("saved_audio_file")

        temporary_file = False
        file_path = None

        try:

            # Önceden kaydedilmiş ses kullanılıyorsa
            if saved_audio_filename:

                saved_audio_filename = os.path.basename(
                    saved_audio_filename
                )

                file_path = os.path.join(
                    RECORDINGS_FOLDER,
                    saved_audio_filename
                )

                if not os.path.isfile(file_path):
                    raise Exception(
                        "Kaydedilmiş ses dosyası bulunamadı."
                    )

                audio_file = saved_audio_filename

            # Yeni yüklenen veya mikrofondan alınan ses
            else:

                if "audio_file" not in request.files:
                    raise Exception("Ses dosyası bulunamadı.")

                file = request.files["audio_file"]

                if file.filename == "":
                    raise Exception(
                        "Lütfen bir ses dosyası seçin."
                    )

                extension = os.path.splitext(
                    file.filename
                )[1].lower()

                if extension not in [
                    ".wav", ".mp3", ".m4a", ".webm", ".ogg"
                ]:
                    extension = ".wav"

                filename = f"{uuid.uuid4().hex}{extension}"

                file_path = os.path.join(
                    UPLOAD_FOLDER,
                    filename
                )

                file.save(file_path)

                temporary_file = True

            # Ses özelliklerini çıkar
            features = extract_features(file_path).reshape(1, -1)

            # Model tahmini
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

            # Kişisel not ve bağlam önerileri
            if prediction != "Tanımlanamadı":

                word_info = word_data.get(prediction, {})

                personal_note = word_info.get(
                    "personal_note",
                    ""
                )

                context_suggestions = word_info.get(
                    "context_suggestions",
                    []
                )

            # Tahmin geçmişine ekle
            history = load_history()

            history.append({
                "date": datetime.now().strftime("%d.%m.%Y"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "prediction": prediction,
                "confidence": confidence,
                "suggestions": suggestions,
                "audio_file": audio_file
            })

            save_history(history)

        except Exception as e:

            error = f"Ses dosyası işlenirken hata oluştu: {e}"

        finally:

            # Geçici ses dosyasını sil
            if (
                temporary_file
                and file_path
                and os.path.exists(file_path)
            ):
                os.remove(file_path)

    # GET ve POST isteklerinin ikisinde de sayfayı döndür
    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        suggestions=suggestions,
        context_suggestions=context_suggestions,
        error=error,
        profile=profile,
        audio_file=audio_file,
        personal_note=personal_note,
        saved_recordings=saved_recordings_list,
        active_page="home"
    )



# -----------------------------
# MİKROFON SESİNİ KALICI KAYDET
# -----------------------------

@app.route("/save-recording", methods=["POST"])
def save_recording():

    if "audio_file" not in request.files:

        return jsonify({
            "success": False,
            "message": "Ses dosyası bulunamadı."
        }), 400

    file = request.files["audio_file"]

    recording_name = request.form.get(
        "recording_name",
        ""
    ).strip()

    if not recording_name:

        return jsonify({
            "success": False,
            "message": "Lütfen ses kaydı için bir isim girin."
        }), 400

    if file.filename == "":

        return jsonify({
            "success": False,
            "message": "Ses dosyası seçilmedi."
        }), 400

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in [
        ".wav",
        ".mp3",
        ".m4a",
        ".webm",
        ".ogg"
    ]:

        extension = ".wav"

    filename = f"{uuid.uuid4().hex}{extension}"

    file_path = os.path.join(
        RECORDINGS_FOLDER,
        filename
    )

    file.save(file_path)

    metadata = load_recording_metadata()

    metadata[filename] = {
        "name": recording_name,
        "date": datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    }

    save_recording_metadata(metadata)

    return jsonify({
        "success": True,
        "filename": filename,
        "name": recording_name,
        "message": "Ses kaydı başarıyla kaydedildi."
    })

# -----------------------------
# PROFİL VE KELİME YÖNETİMİ
# -----------------------------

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

    # Modelin tanıdığı bütün kelimeleri al.
    words = sorted(

        [str(word) for word in label_encoder.classes_],

        key=str.casefold

    )

    word_data = load_word_data()

    return render_template(
    "profile.html",
    profile=profile,
    message=message,
    words=words,
    word_data=word_data,
    active_page="profile"
)


# -----------------------------
# KELİME BİLGİLERİNİ KAYDET
# -----------------------------

@app.route("/save-word-data", methods=["POST"])
def save_word_data():

    word = request.form.get(
        "word",
        ""
    ).strip()

    personal_note = request.form.get(
        "personal_note",
        ""
    ).strip()

    suggestions_text = request.form.get(
        "context_suggestions",
        ""
    )

    # Her satırı ayrı bir öneri olarak kaydet.
    context_suggestions = [

        line.strip()

        for line in suggestions_text.splitlines()

        if line.strip()

    ]

    if not word:

        return redirect(url_for("profile_page"))

    word_data = load_word_data()

    if word not in word_data:

        word_data[word] = {}

    word_data[word]["personal_note"] = personal_note

    word_data[word]["context_suggestions"] = context_suggestions

    write_word_data(word_data)

    return redirect(

        url_for(
            "profile_page",
            saved_word=word
        )

    )


# -----------------------------
# YENİ KELİME EKLE
# -----------------------------

@app.route("/add-word", methods=["POST"])
def add_word():

    new_word = request.form.get(
        "new_word",
        ""
    ).strip().lower()

    if not new_word:

        return redirect(url_for("profile_page"))

    dataset_path = "dataset"

    word_path = os.path.join(
        dataset_path,
        new_word
    )

    if os.path.exists(word_path):

        return redirect(url_for("profile_page"))

    os.makedirs(word_path, exist_ok=True)

    word_data = load_word_data()

    if new_word not in word_data:

        word_data[new_word] = {

            "general_suggestions": [],

            "personal_note": "",

            "context_suggestions": []

        }

    write_word_data(word_data)

    return redirect(url_for("profile_page"))


# -----------------------------
# HAKKINDA SAYFASI
# -----------------------------

@app.route("/about")
def about():

    return render_template(
        "about.html",
        active_page="about"
    )


# -----------------------------
# TAHMİN GEÇMİŞİ
# -----------------------------

@app.route("/history")
def history_page():

    history = load_history()

    history = list(reversed(history))

    return render_template(
        "history.html",
        history=history,
        active_page="history"
    )


# -----------------------------
# UYGULAMAYI BAŞLAT
# -----------------------------

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5001,

        debug=True

    )