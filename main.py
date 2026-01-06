from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState
import datetime, uvicorn, json, os, wave, time
from vosk import Model, KaldiRecognizer
from fastapi.middleware.cors import CORSMiddleware

SAMPLE_RATE = 16000
AUDIO_DIR = "audio_recordings"
os.makedirs(AUDIO_DIR, exist_ok=True)
model = Model("models/vosk-model-en-us-0.22-lgraph")
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # "*" permite conexões de qualquer IP (ESP32, Postman, Navegador)
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos os métodos
    allow_headers=["*"],  # Permite todos os cabeçalhos
)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(f"Cliente conectado: {websocket.client}")

    # Inicializa o Vosk informando que o áudio virá em 16000Hz
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    
    # Variáveis de controle de gravação
    wav_file = None
    receiving_audio = False
    
    # Gera um nome de arquivo único baseado na data/hora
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
            wav_file = None
            
            
@app.websocket("/123ws")
async def audio_websocket(websocket: WebSocket):
    await websocket.accept()
    print(f"[AUDIO] Cliente conectado: {websocket.client}")

    # Instancia o reconhecedor para esta conexão específica
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    rec.SetWords(True)
    rec.SetPartialWords(True)
    # Flag para controlar o print de "Recebendo áudio"
    receiving_audio = False

    try:
        while True:
            # receive() genérico: aceita tanto texto quanto binário
            data = await websocket.receive()

            # CASO 1: Recebeu Texto (Ex: Botão pressionado sem áudio)
            if "text" in data:
                print(f"\n[MENSAGEM] Comando de texto recebido: {data['text']}")
                receiving_audio = False # Reseta flag visual

            # CASO 2: Recebeu Binário (Áudio PCM)
            elif "bytes" in data:
                try:
                    audio_chunk = data["bytes"]
                    if rec.AcceptWaveform(audio_chunk):
                        result = json.loads(rec.Result())
                        text = result.get("text", "")
                        print(f"\n\n--> !!! TRANSCRIÇÃO FINAL: '{text}'\n")
                    else:
                        # Opcional: Resultados parciais (enquanto a pessoa ainda fala)
                        partial = json.loads(rec.PartialResult())
                        print(partial['partial'], end="\r")
                    # Feedback visual para o usuário saber que o áudio está chegando
                    # Imprime um ponto na mesma linha para não poluir o log
                    if not receiving_audio:
                        print("\n[AUDIO] Recebendo stream de áudio do ESP32...", end="", flush=True)
                        receiving_audio = True
                    else:
                        # Imprime pontos para indicar fluxo de dados
                        print(".", end="", flush=True)

                except Exception as e:
                    print(f"\n[ERRO] Ao processar áudio: {e}")
                    receiving_audio = False # Reseta flag visual
    except WebSocketDisconnect:
        print("\nCliente desconectado")
    except Exception as e:
        print(f"\nErro: {e}")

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