"""Chatbot: assinatura do contexto, privacidade e montagem do pedido (sem chamar o Gemini de verdade)."""

import json

import httpx
import pytest

from backend import chatbot, config


def contexto_exemplo():
    resultado = {"nome": "Normal", "confianca_baixa": False,
                 "pontuacoes": [{"nome": "Normal", "pontuacao": 0.7}, {"nome": "Batimento anormal", "pontuacao": 0.3}]}
    qualidade = {"aprovada": True, "avisos": [], "problemas": []}
    return chatbot.contexto_da_analise(resultado, qualidade, "2026-11-16T10:00:00-03:00")


def test_assinatura_valida_e_alterada():
    ctx = contexto_exemplo()
    assert chatbot.verificar(ctx)["classe_prevista"] == "Normal"
    ctx["dados"] = ctx["dados"].replace('"Normal"', '"Infarto do miocárdio"', 1)
    with pytest.raises(chatbot.ErroChat):
        chatbot.verificar(ctx)


def test_assinatura_sobrevive_ao_navegador():
    """O navegador faz JSON.parse/JSON.stringify do contexto inteiro: o texto assinado não pode mudar."""
    ctx = json.loads(json.dumps(contexto_exemplo()))
    assert chatbot.verificar(ctx)["pontuacoes"]["Normal"] == 0.7


def test_contexto_sem_imagem():
    dados = json.loads(contexto_exemplo()["dados"])
    assert set(dados) == {"data_analise", "qualidade_aprovada", "avisos_qualidade", "problemas_qualidade",
                          "classe_prevista", "pontuacoes", "confianca_baixa"}


@pytest.mark.parametrize("texto,proibido", [
    ("meu email é fulana.silva@exemplo.com", "fulana.silva@exemplo.com"),
    ("CPF 123.456.789-09", "123.456.789-09"),
    ("CPF 12345678909", "12345678909"),
    ("liga (48) 99123-4567", "99123-4567"),
])
def test_mascarar_dados_pessoais(texto, proibido):
    assert proibido not in chatbot.mascarar(texto)


def test_mascarar_nao_estraga_texto_normal():
    t = "O que é a onda P e o complexo QRS na derivação V1?"
    assert chatbot.mascarar(t) == t


def test_pedido_ao_gemini(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    capturado = {}

    def transporte(request: httpx.Request):
        capturado["url"] = str(request.url)
        capturado["chave"] = request.headers.get("x-goog-api-key")
        capturado["corpo"] = json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Olá!"}]}}]})

    cliente = httpx.Client(transport=httpx.MockTransport(transporte))
    resposta = chatbot.perguntar(contexto_exemplo(), "Meu CPF é 123.456.789-09, o que é QRS?",
                                 [{"papel": "assistente", "texto": "Oi"}], cliente=cliente)
    assert resposta == "Olá!"
    assert "generateContent" in capturado["url"] and capturado["chave"] == "chave-falsa"
    corpo = json.dumps(capturado["corpo"], ensure_ascii=False)
    assert "123.456.789-09" not in corpo
    assert "Normal" in corpo                       # o resultado vai no contexto
    assert "base64" not in corpo and "jpeg" not in corpo.lower()
    assert capturado["corpo"]["contents"][0]["role"] == "model"


def test_gemini_limite_429(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    cliente = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    with pytest.raises(chatbot.ErroChat) as e:
        chatbot.perguntar(contexto_exemplo(), "Oi?", cliente=cliente)
    assert e.value.status == 429


def test_pergunta_vazia_ou_longa(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    with pytest.raises(chatbot.ErroChat):
        chatbot.perguntar(contexto_exemplo(), "   ")
    with pytest.raises(chatbot.ErroChat):
        chatbot.perguntar(contexto_exemplo(), "x" * (config.CHAT_MAX_PERGUNTA + 1))
