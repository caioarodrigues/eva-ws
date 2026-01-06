import wave
import json
from vosk import Model, KaldiRecognizer

wf = wave.open("audio_recordings/rec_20260106_104631.wav", "rb")
model = Model("models/vosk-model-en-us-0.22-lgraph")
rec = KaldiRecognizer(model, wf.getframerate())

while True:
    data = wf.readframes(16_000)
    if len(data) == 0:
        break
    if rec.AcceptWaveform(data):
        print(json.loads(rec.Result()))

print(json.loads(rec.FinalResult()))
