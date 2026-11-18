"""Configurações centrais. Valores podem ser trocados por variáveis de ambiente (.env)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

PASTA_MODELOS = Path(os.getenv("ECG_PASTA_MODELOS", RAIZ / "models"))
ARQ_ONNX = PASTA_MODELOS / "modelo_ecg.onnx"
ARQ_META = PASTA_MODELOS / "modelo_ecg.json"
ARQ_RESULTADO_TESTE = PASTA_MODELOS / "resultado_teste.json"
PASTA_FRONTEND = RAIZ / "frontend"

# Limites de upload
MAX_BYTES = 10 * 1024 * 1024          # 10 MB
MIN_LARGURA, MIN_ALTURA = 600, 400    # pixels
MAX_PIXELS = 30_000_000               # 30 megapixels (protege contra "bombas" de descompressão)
FORMATOS_ACEITOS = {"PNG", "JPEG"}

# Limite de requisições por IP (janela de 60 s)
LIMITE_ANALISE_MIN = int(os.getenv("ECG_LIMITE_ANALISE_MIN", "20"))
LIMITE_CHAT_MIN = int(os.getenv("ECG_LIMITE_CHAT_MIN", "10"))

# Chatbot (D6, D27)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()   # D38
GEMINI_TIMEOUT_S = 25.0
CHAT_MAX_PERGUNTA = 500
CHAT_MAX_HISTORICO = 6
