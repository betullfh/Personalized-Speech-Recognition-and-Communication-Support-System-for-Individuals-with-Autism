import os
from pydub import AudioSegment

INPUT_FOLDER = "dataset"

for root, dirs, files in os.walk(INPUT_FOLDER):
    for file in files:
        if file.endswith(".m4a"):
            m4a_path = os.path.join(root, file)
            wav_path = m4a_path.replace(".m4a", ".wav")

            try:
                audio = AudioSegment.from_file(m4a_path, format="m4a")
                audio = audio.set_channels(1).set_frame_rate(16000)
                audio.export(wav_path, format="wav")

                print("OK:", wav_path)

            except Exception as e:
                print("HATA:", m4a_path, e)