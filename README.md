# OTİZMLİ BİREYLER İÇİN KİŞİYE ÖZEL KONUŞMA TANIMA 
SİSTEMİ

##  Proje Hakkında

Bu proje, otizmli bireylerin kendilerine özgü konuşma ve telaffuz özelliklerini öğrenebilen kişiye özel bir konuşma tanıma sistemi geliştirmek amacıyla hazırlanmıştır.

Genel konuşma tanıma sistemleri standart konuşma verileri ile eğitildiğinden, otizmli bireylerin farklı telaffuzlarını her zaman doğru şekilde algılayamayabilmektedir. Bu projede ise yalnızca belirli bir bireye ait ses kayıtları kullanılarak kişiselleştirilmiş bir makine öğrenmesi modeli geliştirilmiştir.

Sistem, yüklenen ses kayıtlarını analiz ederek;

- Kelime tahmini yapar.
- Güven oranını hesaplar.
- Alternatif kelime önerileri sunar.
- Refakatçi tarafından girilen profil bilgilerini görüntüler.
- Yüklenen ses kaydını tekrar dinleyebilme imkanı sağlar.

---

# Amaç

Otizmli bireylerin kendilerine özgü konuşma biçimlerini öğrenebilen bir sistem geliştirerek iletişim süreçlerini desteklemek ve söylemek istedikleri kelimelerin daha doğru anlaşılmasına katkı sağlamaktır.

---

# Kullanılan Teknolojiler

- Python
- Flask
- Librosa
- NumPy
- Scikit-learn
- Joblib
- HTML
- CSS
- JavaScript

---

# Kullanılan Algoritmalar

## Özellik Çıkarma

- MFCC (Mel Frequency Cepstral Coefficients)
- Delta
- Delta-Delta

## Sınıflandırma

- Random Forest Classifier

---

# Veri Seti

Veri seti proje kapsamında oluşturulmuştur.

Özellikler

- 29 farklı kelime
- Toplam 435 ses kaydı
- Her kelime yaklaşık 15 tekrar
- WAV formatı
- 16 kHz örnekleme frekansı

Veri yapısı

```
dataset/
│
├── hayir/
├── hasta/
├── ilac/
├── aciyor/
├── ...
```

---

# ⚙️ Sistemin Çalışma Adımları

1. Ses kayıtlarının toplanması
2. MP4/M4A kayıtlarının WAV formatına dönüştürülmesi
3. MFCC özelliklerinin çıkarılması
4. Random Forest modelinin eğitilmesi
5. Modelin kaydedilmesi
6. Kullanıcıdan yeni ses alınması
7. Kelime tahmini yapılması
8. Güven oranı hesaplanması
9. Alternatif önerilerin sunulması

---

# Proje Dosyaları

## app.py

Flask tabanlı web uygulamasıdır.

Görevleri

- Ses dosyası yükleme
- Tahmin yapma
- Güven oranı gösterme
- Alternatif öneriler
- Profil yönetimi

---

## train_model.py

Model eğitim dosyasıdır.

Görevleri

- Veri setini okur.
- MFCC özelliklerini çıkarır.
- Random Forest modelini eğitir.
- Modeli kaydeder.

---

## convert_to_wav.py

Telefon ile alınan MP4/M4A kayıtlarını WAV formatına dönüştürür.

---

## predict.py

Komut satırından tek bir ses dosyası üzerinde tahmin yapmak için kullanılır.

Örnek

```
python predict.py test.wav
```

---

## speech_model.pkl

Eğitilmiş Random Forest modelidir.

---

## label_encoder.pkl

Kelime etiketlerini sayıya ve tekrar kelimeye dönüştürmek için kullanılır.

---

## profile.json

Refakatçi tarafından girilen bilgileri saklar.

---

# Web Arayüzü

Sistemde iki temel ekran bulunmaktadır.

## Ana Sayfa

- Ses dosyası yükleme
- Tahmin sonucu
- Güven oranı
- Alternatif öneriler
- Ses kaydını dinleme

## Refakatçi Profil Yönetimi

- Ad Soyad
- Yaş
- Yakını
- Acil iletişim
- İletişim notu

---

# Model Performansı

| Metrik | Sonuç |
|---------|--------|
| Accuracy | %70.37 |
| Precision | %70 |
| Recall | %70 |
| F1-Score | %67 |

---

# Güven Oranı

Random Forest modeli, her kelime için olasılık değeri üretmektedir.

En yüksek olasılığa sahip kelime tahmin sonucu olarak seçilir.

Örneğin

```
Hayır      %72

Hasta      %18

İlaç       %10
```

Sistem

```
Tahmin

Hayır

Güven

%72
```

şeklinde sonuç göstermektedir.

---

# Gelecek Çalışmalar

- Gerçek zamanlı konuşma tanıma
- Mikrofon desteği
- Text-to-Speech (TTS)
- Mobil uygulama geliştirilmesi
- Daha büyük veri setleri
- Daha fazla kelime
- Farklı bireyler için kişiye özel modeller

---

# Kullanım

Model eğitmek için

```
python train_model.py
```

Web uygulamasını çalıştırmak için

```
python app.py
```

Test yapmak için

```
python predict.py test.wav
```

---

#  Geliştirici

Betül Fikriye TuRAN

Kocaeli Üniversitesi

Yazılım Mühendisliği

Bitirme Projesi