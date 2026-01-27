# Backend do meu projeto de TCC: Assistente Virtual Embarcada (EVA)

Este projeto implementa um servidor backend assíncrono em **Python** utilizando **FastAPI** para processamento de voz. Ele atua como o núcleo de um assistente virtual, recebendo áudio em tempo real via WebSocket, realizando a transcrição (Speech-to-Text) com **Vosk** e processando comandos de linguagem natural (NLP), à partir de uma Rede Neural Artificial personalizada implementada neste projeto.

O sistema utiliza o modelo de linguagem inglês (`vosk-model-en-us-0.22-lgraph`) e opera em uma arquitetura distribuída para receber de um cliente IoT (como ESP32) o sinal de áudio.

O firmware que será executando dentro do projeto desse sistema embarcado está neste outro repositório: https://github.com/caioarodrigues/eva-firmware

## 🚀 Funcionalidades

* **Streaming de Áudio em Tempo Real:** Websocket dedicado (`/ws`) para recebimento contínuo de áudio.
* **Speech-to-Text Offline (STT):** Transcrição local utilizando o modelo `vosk-model-en-us-0.22-lgraph`, garantindo privacidade e baixa latência.
* **Processamento de NLP:** Classificação de intenções e extração de entidades através do módulo `ml.text_processor` (baseado em scikit-learn).
* **Fila de Eventos Assíncrona:** Desacoplamento entre a recepção de áudio e o consumo de comandos processados.
* **Controle de Sessão:** Comandos de texto via socket (`start_recording`, `stop_recording`) para gerenciamento do fluxo.
* **Rota única para receber o resultado do processamento de áudio**: Há um outro WebSocket em (`/ws/get-processed-audio`) para recebre o último resultado do processamento feito pelo servidor.

## 🛠️ Tecnologias e Dependências

As principais tecnologias definidas no `requirements.txt` incluem:

* **Core:** Python 3.13.3+
* **Web Server:** `fastapi`, `uvicorn`, `websockets`
* **ML & Audio:** `vosk`, `scikit-learn`, `numpy`, `scipy`
* **Utilitários:** `asyncio` (nativo), `requests`

## 📂 Estrutura do Projeto

A organização dos arquivos reflete o exemplo de configuração definida abaixo:

```bash
.
├── main.py                 # Servidor FastAPI e lógica de WebSockets
├── constants.py            # Configurações globais (SAMPLE_RATE, caminhos)
├── requirements.txt        # Lista exata de dependências
└── ml/
    ├── text_processor.py   # Lógica de NLP e treinamento
    ├── utils.py   # Funções utilitárias para trabalhar com a classe TextProcessor
    └── models/             # Diretório de armazenamento dos modelos Vosk
        └── vosk-model-en-us-0.22-lgraph/  # Modelo descompactado aqui
```

## 👾 Como executar este projeto?
```bash
  # Linux:

  python3 -m venv venv 
  cd . ./venv/bin/activate
  pip install -r requirements.txt
  make init

  # Windows (cmd)
  python -m venv venv 
  venv\Scripts\activate
  pip install -r requirements.txt
  python main.py 
```

