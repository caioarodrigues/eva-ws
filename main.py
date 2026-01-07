from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import datetime, uvicorn, json, os, wave, time
from vosk import Model, KaldiRecognizer
from fastapi.middleware.cors import CORSMiddleware
from ml.text_processor import TextProcessor

SAMPLE_RATE = 16000
AUDIO_DIR = "audio_recordings"
os.makedirs(AUDIO_DIR, exist_ok=True)
model = Model("ml/models/vosk-model-en-us-0.22-lgraph")
rec = KaldiRecognizer(model, SAMPLE_RATE)
app = FastAPI()
last_wav_file: str
tp = TextProcessor()
tp.train()
is_recording = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*"
    ],  # "*" permite conexões de qualquer IP (ESP32, Postman, Navegador)
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos os métodos
    allow_headers=["*"],  # Permite todos os cabeçalhos
)


@app.websocket("/ws")
async def receive_audio(websocket: WebSocket):
    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")

    global rec
    
    try:
        while True:
            data = await websocket.receive()
            
            if "text" in data:
                command = data["text"]
                print(f"\n[COMANDO RECEBIDO] {command}")
                
                if command == "stop_recording":
                    print("\n[INFO] Comando de parada recebido. Finalizando gravação...")

                    await websocket.close()
                elif command == "start_recording":
                    print("\n[INFO] Comando de início de gravação recebido.")
                    
            if "bytes" in data:
                audio_chunk = data["bytes"]

                recording = rec.AcceptWaveform(audio_chunk)
                
                if recording:
                    result = json.loads(rec.Result())
                    print(f"\n[RECONHECIMENTO] Texto reconhecido: {result['text']}")
            

    except WebSocketDisconnect:
        print("\n[WebSocketDisconnect] Cliente desconectado.")
    except Exception as e:
        print(f"\nErro inesperado: {e}")
    finally:
        pass


@app.websocket("/ws/get-processed-audio")
async def get_last_transcription(websocket: WebSocket):
    global last_wav_filename, SAMPLE_RATE, model

    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")

    # wf = wave.open(last_wav_filename, "rb")
    wf = wave.open("audio_recordings/rec_20260106_103532.wav", "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    results = []

    try:
        audio_processed = False
        while True:
            if not audio_processed:
                await websocket.send_json({"status": "processing"})

            audio_data = wf.readframes(SAMPLE_RATE)

            if len(audio_data) == 0:
                print("\n[INFO] Fim do arquivo de áudio alcançado.")
                break

            if rec.AcceptWaveform(audio_data):
                result = json.loads(rec.Result())
                processed_text = tp.process_text(
                    result["text"]
                )  # extrai o campo "text" do resultado da transcrição
                refined_processed_text = tp.get_refined_processed_text(processed_text)

                print(f"\n[TRANSCRIÇÃO] Texto: {result['text']}")
                print("[PROCESSAMENTO] Resultado:", processed_text)
                print(f"[PROCESSAMENTO REFINADO] Resultado: {refined_processed_text}")
                results.append(refined_processed_text)
                await websocket.send_json(
                    {
                        "status": "processed",
                        "intent": refined_processed_text.intent,
                        "entities": refined_processed_text.entities,
                        "action": refined_processed_text.action,
                    }
                )
    except WebSocketDisconnect:
        print("\nCliente desconectado")
    except Exception as e:
        print(f"\nErro: {e}")
    finally:
        pass
        #await websocket.send_json({"results": results})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8888)
