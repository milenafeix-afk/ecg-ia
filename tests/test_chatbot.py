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


def test_pedido_leva_explicacao_e_metricas_da_classe(monkeypatch):
    """A explicação da classe prevista e as métricas do teste vão no pedido (sem imagem, sem dado pessoal)."""
    from backend import textos
    resultado = {"nome": "Histórico de infarto", "confianca_baixa": False,
                 "pontuacoes": [{"nome": "Histórico de infarto", "pontuacao": 0.99}]}
    ctx = chatbot.contexto_da_analise(resultado, {"aprovada": True, "avisos": [], "problemas": []}, "2026-12-07")
    pedido = chatbot.montar_pedido(chatbot.verificar(ctx), "O que quer dizer?", [])
    sistema = pedido["systemInstruction"]["parts"][0]["text"]
    assert textos.CLASSES["historico_infarto"]["explicacao"] in sistema
    assert textos.CLASSES["normal"]["explicacao"] not in sistema      # só a classe prevista
    if config.ARQ_RESULTADO_TESTE.exists():
        info = chatbot.informacoes_do_projeto(chatbot.verificar(ctx))
        por_classe = info["teste_do_modelo"]["por_classe"]
        assert set(por_classe) == {c["nome"] for c in textos.CLASSES.values()}
        assert "imagens desta classe" in por_classe["Histórico de infarto"]["sensibilidade_em_palavras"]
    assert "base64" not in sistema and "jpeg" not in sistema.lower()


def test_contagens_da_matriz():
    matriz = {"linhas_real_colunas_previsto": ["a", "b"], "valores": [[3, 1], [2, 5]]}
    c = chatbot._contagens(matriz, "b")
    assert c["sensibilidade_em_palavras"].startswith("reconheceu 5 das 7")
    assert c["precisao_em_palavras"].startswith("das 6 vezes") and c["precisao_em_palavras"].endswith("5 estavam certas")
    assert chatbot._contagens({}, "b") == {}


def test_pedido_sem_classe_prevista():
    """Imagem recusada pela qualidade: sem classe, sem explicação de classe, e o pedido continua válido."""
    ctx = chatbot.contexto_da_analise(None, {"aprovada": False, "avisos": [], "problemas": [{"mensagem": "x"}]}, "d")
    info = chatbot.informacoes_do_projeto(chatbot.verificar(ctx))
    assert "explicacao_da_classe_prevista" not in info


def test_gemini_sobrecarregado_503(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    cliente = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(chatbot.ErroChat) as e:
        chatbot.perguntar(contexto_exemplo(), "Oi?", cliente=cliente)
    assert e.value.status == 503 and "sobrecarregado" in e.value.mensagem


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
