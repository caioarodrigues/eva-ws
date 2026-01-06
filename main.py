from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState
import datetime, uvicorn, json, os, wave, time
from vosk import Model, KaldiRecognizer
from fastapi.middleware.cors import CORSMiddleware

SAMPLE_RATE = 16000
AUDIO_DIR = "audio_recordings"
os.makedirs(AUDIO_DIR, exist_ok=True)
model = Model("models/vosk-model-en-us-0.22-lgraph")
rec = KaldiRecognizer(model, SAMPLE_RATE)
app = FastAPI()
last_wav_file: str

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # "*" permite conexões de qualquer IP (ESP32, Postman, Navegador)
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos os métodos
    allow_headers=["*"],  # Permite todos os cabeçalhos
)

@app.websocket("/ws")
async def receive_audio(websocket: WebSocket):
    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")

    global last_wav_filename
    wav_file = None
    receiving_audio = False
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(AUDIO_DIR, f"rec_{timestamp}.wav")

    try:
        initial_time = None
        while True:
            data = await websocket.receive()

            if "bytes" in data:                
                audio_chunk = data["bytes"]
                current_time = time.time()

                if initial_time is None:
                    initial_time = time.time()

                if current_time - initial_time >= 5:
                    print("\n[INFO] Tempo máximo de gravação atingido (5 segundos). Finalizando...")
                    await websocket.close()
                    initial_time = None
                    
                    break

                # 1. Lógica de Persistência (Salvar em Disco)
                if wav_file is None:
                    print(f"\n[GRAVAÇÃO] Iniciando novo arquivo: {filename}")
                    # Abre o arquivo .wav para escrita
                    wav_file = wave.open(filename, 'wb')
                    wav_file.setnchannels(1)      # Mono
                    wav_file.setsampwidth(2)      # 2 bytes (16-bit PCM)
                    wav_file.setframerate(SAMPLE_RATE)
                
                # Escreve o pedaço atual no disco
                wav_file.writeframes(audio_chunk)

                if not receiving_audio:
                    print("[AUDIO] Processando e Gravando...", end="", flush=True)
                    receiving_audio = True
                else:
                    print(".", end="", flush=True)
                
    except WebSocketDisconnect:
        print("\nCliente desconectado.")
    except Exception as e:
        print(f"\nErro inesperado: {e}")
    finally:
        # Fecha o arquivo WAV corretamente se ele estiver aberto
        if wav_file:
            wav_file.close()
            print(f"\n[ARQUIVO] Arquivo de áudio salvo e fechado: {filename}")
            last_wav_filename = filename
            wav_file = None
            
@app.get("/get-last-transcription")
async def get_last_transcription():
    global last_wav_filename, SAMPLE_RATE, model
    wf = wave.open("audio_recordings/rec_20260106_104631.wav", "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    
    try:

        while True:
                audio_data = wf.readframes(SAMPLE_RATE)
                
                if len(audio_data) == 0:
                    print("\n[INFO] Fim do arquivo de áudio alcançado.")
                    break

                if rec.AcceptWaveform(audio_data):
                    print(json.loads(rec.Result()))                    
    except WebSocketDisconnect:
        print("\nCliente desconectado")
    except Exception as e:
        print(f"\nErro: {e}")
    finally:
        return json.loads(rec.FinalResult())

        
#@app.websocket("/ws")
#async def websocket_endpoint(websocket: WebSocket):
#    # Aceita a conexão vinda do ESP32
#    await websocket.accept()
#    print(f"Cliente conectado: {websocket.client}")
#    
#    try:
#        while True:
#            # Espera receber texto (bloqueia até chegar algo)
#            data = await websocket.receive_text()
#            print(f"Mensagem recebida do ESP32: {data}")
#            
#            # Opcional: Enviar confirmação de volta ao ESP32
#            # await websocket.send_text("Recebido pelo PC!")
#            
#    except WebSocketDisconnect:
#        print("Cliente desconectado")

if __name__ == "__main__":
    # '0.0.0.0' permite conexões de outros dispositivos na rede
    uvicorn.run(app, host="0.0.0.0", port=8888)