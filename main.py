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
processed_audio_result = []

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

    global rec, processed_audio_result
    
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
                    processed_text = tp.process_text(result["text"])  # extrai o campo "text" do resultado da transcrição
                    refined_processed_text = tp.get_refined_processed_text(processed_text)
                    processed_audio_result.append(refined_processed_text)
                    
                    print(f"\n[RECONHECIMENTO] Texto reconhecido: {result['text']}")
                    print("[PROCESSAMENTO] Resultado:", processed_text)
                    print(f"[PROCESSAMENTO REFINADO] Resultado: {refined_processed_text}")
            

    except WebSocketDisconnect:
        print("\n[WebSocketDisconnect] Cliente desconectado.")
    except Exception as e:
        print(f"\nErro inesperado: {e}")
    finally:
        pass


@app.websocket("/ws/get-processed-audio")
async def get_last_transcription(websocket: WebSocket):
    global SAMPLE_RATE, processed_audio_result

    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")


    try:
        while True:
            audio_processed = len(processed_audio_result) > 0
            
            if not audio_processed:
                await websocket.send_json({"status": "processing"})

            
            await websocket.send_json(
                {
                    "status": "processed",
                    "intent": processed_audio_result[0].intent, # type: ignore
                    "entities": processed_audio_result[0].entities, # type: ignore
                    "action": processed_audio_result[0].action, # type: ignore
                }
            )
    except WebSocketDisconnect:
        print("\nCliente desconectado")
    except Exception as e:
        print(f"\nErro: {e}")
    finally:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8888)
