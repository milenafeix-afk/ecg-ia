"""
API própria (FastAPI) e servidor do front-end.

Como rodar (na raiz do projeto):
    .venv\\Scripts\\python -m uvicorn backend.app:app --port 8000
e abrir http://localhost:8000. A documentação automática da API fica em /docs.

Privacidade: a imagem chega no CORPO da requisição (não como formulário
multipart) para o servidor nunca precisar gravá-la num arquivo temporário.
Nada é gravado, e nenhum log registra imagem ou resultado.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import analise, chatbot, config, relatorio, textos
from .modelo import ModeloECG, ModeloIndisponivel
from .qualidade import ErroImagem

ESTADO: dict = {"modelo": None, "erro_modelo": None}


def carregar_modelo() -> None:
    try:
        ESTADO["modelo"] = ModeloECG(config.ARQ_ONNX, config.ARQ_META)
        ESTADO["erro_modelo"] = None
    except ModeloIndisponivel as e:
        ESTADO["modelo"], ESTADO["erro_modelo"] = None, str(e)


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    carregar_modelo()
    yield


app = FastAPI(
    title="API de análise de imagens de ECG (projeto acadêmico)",
    description=textos.AVISO_GERAL,
    version="0.1.0",
    lifespan=ciclo_de_vida,
)


# ------------------------------------------------------------ segurança

@app.middleware("http")
async def cabecalhos_seguranca(request: Request, call_next):
    resposta = await call_next(request)
    resposta.headers["X-Content-Type-Options"] = "nosniff"
    resposta.headers["X-Frame-Options"] = "DENY"
    resposta.headers["Referrer-Policy"] = "no-referrer"
    resposta.headers["Cache-Control"] = "no-store"
    if not request.url.path.startswith("/docs") and not request.url.path.startswith("/openapi"):
        resposta.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
    return resposta


class LimiteRequisicoes:
    """Limite simples por IP numa janela de 60 s (guardado só na memória, sem registrar conteúdo)."""

    def __init__(self, por_minuto: int):
        self.por_minuto = por_minuto
        self.acessos: dict[str, deque] = defaultdict(deque)
        self.trava = threading.Lock()

    def __call__(self, request: Request) -> None:
        ip = request.client.host if request.client else "?"
        agora = time.monotonic()
        with self.trava:
            fila = self.acessos[ip]
            while fila and agora - fila[0] > 60:
                fila.popleft()
            if len(fila) >= self.por_minuto:
                raise HTTPException(429, "Muitas requisições. Espere um minuto e tente de novo.")
            fila.append(agora)


limite_analise = LimiteRequisicoes(config.LIMITE_ANALISE_MIN)
limite_chat = LimiteRequisicoes(config.LIMITE_CHAT_MIN)


@app.exception_handler(ErroImagem)
async def _erro_imagem(request: Request, e: ErroImagem):
    return JSONResponse({"erro": e.codigo, "detail": e.mensagem}, status_code=e.status)


@app.exception_handler(chatbot.ErroChat)
async def _erro_chat(request: Request, e: chatbot.ErroChat):
    return JSONResponse({"erro": "chat", "detail": e.mensagem}, status_code=e.status)


# ------------------------------------------------------------ entrada

TIPOS_ACEITOS = {"image/png", "image/jpeg", "image/jpg", "application/octet-stream"}


async def ler_imagem(request: Request) -> bytes:
    tipo = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if tipo not in TIPOS_ACEITOS:
        raise ErroImagem("formato_invalido", "Envie uma imagem PNG ou JPEG (corpo da requisição).", 415)
    declarado = request.headers.get("content-length")
    if declarado and declarado.isdigit() and int(declarado) > config.MAX_BYTES:
        raise ErroImagem("arquivo_grande", "O arquivo passa de 10 MB.", 413)
    partes, total = [], 0
    async for bloco in request.stream():
        total += len(bloco)
        if total > config.MAX_BYTES:
            raise ErroImagem("arquivo_grande", "O arquivo passa de 10 MB.", 413)
        partes.append(bloco)
    return b"".join(partes)


def ler_recorte(recorte: str | None) -> list[float] | None:
    if not recorte:
        return None
    try:
        valores = [float(v) for v in recorte.split(",")]
    except ValueError:
        raise ErroImagem("recorte_invalido", "Recorte deve ser x0,y0,x1,y1 (frações de 0 a 1).")
    return valores


# ------------------------------------------------------------ endpoints

@app.get("/api/saude", summary="Situação do servidor e do modelo")
def saude():
    return {
        "status": "ok",
        "modelo_carregado": ESTADO["modelo"] is not None,
        "erro_modelo": ESTADO["erro_modelo"],
        "chatbot_configurado": bool(config.GEMINI_API_KEY),
        "aviso": textos.AVISO_GERAL,
    }


@app.get("/api/modelo", summary="Informações do modelo e métricas do teste (se disponíveis)")
def info_modelo():
    m: ModeloECG | None = ESTADO["modelo"]
    metricas = None
    try:
        metricas = json.loads(config.ARQ_RESULTADO_TESTE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {
        "modelo_carregado": m is not None,
        "descricao": m.meta.get("modelo") if m else None,
        "classes": [{"classe": c, "nome": textos.CLASSES.get(c, {}).get("nome", c)} for c in m.classes] if m else None,
        "entrada": {"largura": m.largura, "altura": m.altura} if m else None,
        "base": m.meta.get("base") if m else None,
        "divisao": m.meta.get("divisao") if m else None,
        "metricas_teste": metricas,
        "limitacoes": textos.LIMITACOES,
    }


@app.post("/api/analisar", summary="Analisa uma imagem de ECG (PNG ou JPEG no corpo da requisição)",
          dependencies=[Depends(limite_analise)])
async def analisar(request: Request,
                   rotacao: int = Query(0, description="0, 90, 180 ou 270 (sentido horário)"),
                   recorte: str | None = Query(None, description="x0,y0,x1,y1 em frações de 0 a 1")):
    conteudo = await ler_imagem(request)
    a = await run_in_threadpool(analise.analisar, conteudo, ESTADO["modelo"], rotacao, ler_recorte(recorte))
    corpo = analise.para_json(a)
    if not a.modelo_disponivel:
        corpo["erro_modelo"] = ESTADO["erro_modelo"]
    corpo["contexto_chat"] = chatbot.contexto_da_analise(a.resultado, corpo["qualidade"], corpo["data_analise"])
    return corpo


@app.post("/api/relatorio", summary="Gera o relatório PDF (refaz a análise da imagem enviada)",
          dependencies=[Depends(limite_analise)])
async def gerar_relatorio(request: Request, rotacao: int = Query(0), recorte: str | None = Query(None)):
    conteudo = await ler_imagem(request)
    a = await run_in_threadpool(analise.analisar, conteudo, ESTADO["modelo"], rotacao, ler_recorte(recorte))
    pdf = await run_in_threadpool(relatorio.gerar_pdf, a)
    nome = f"relatorio_ecg_{a.data.strftime('%Y%m%d_%H%M')}.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{nome}"'})


class Mensagem(BaseModel):
    papel: str = Field(pattern="^(usuario|assistente)$")
    texto: str = Field(max_length=4000)


class PedidoChat(BaseModel):
    contexto: dict
    pergunta: str = Field(max_length=config.CHAT_MAX_PERGUNTA)
    historico: list[Mensagem] = Field(default_factory=list, max_length=20)


@app.post("/api/chat", summary="Pergunta ao chatbot sobre o resultado (Gemini)",
          dependencies=[Depends(limite_chat)])
def chat(pedido: PedidoChat):
    resposta = chatbot.perguntar(pedido.contexto, pedido.pergunta, [m.model_dump() for m in pedido.historico])
    return {"resposta": resposta, "aviso": textos.AVISO_GERAL}


# Front-end (montado por último para não esconder as rotas /api)
if config.PASTA_FRONTEND.exists():
    app.mount("/", StaticFiles(directory=config.PASTA_FRONTEND, html=True), name="frontend")
