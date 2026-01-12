from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import datetime, uvicorn, json, os, wave, time, asyncio
from vosk import Model, KaldiRecognizer
from fastapi.middleware.cors import CORSMiddleware
from ml.text_processor import TextProcessor
from constants import SAMPLE_RATE, ml_vosk_model_path

model = Model(ml_vosk_model_path)
rec = KaldiRecognizer(model, SAMPLE_RATE)
app = FastAPI()
tp = TextProcessor()
tp.train()
trascrip_queue = asyncio.Queue()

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

    global rec, trascrip_queue
    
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
                    
                    asyncio.create_task(trascrip_queue.put(refined_processed_text))
                    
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
    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")

    try:
        while True:
            try:
                result = await asyncio.wait_for(trascrip_queue.get(), timeout=1.0)
                
                print(f"\nEnviando resultado processado ao cliente.")

                # if not result:
                #     await websocket.send_json({"status": "processing"})
                #     continue
                
                await websocket.send_json({
                    "status": "processed",
                    "intent": result.intent, 
                    "entities": result.entities, 
                    "action": result.action,
                })
                
            except asyncio.TimeoutError:
                pass
                #await websocket.send_json({"status": "processing"})

    except WebSocketDisconnect:
        print("\nCliente desconectado")
    except Exception as e:
        print(f"\nErro: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8888)
