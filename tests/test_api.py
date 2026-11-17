"""Testes da API (com o modelo FALSO dos testes: os números não significam nada)."""

import imagens_teste as it
from backend import app as modulo_app, chatbot, config, textos


def enviar(cliente, img_bytes, url="/api/analisar", tipo="image/png", **params):
    return cliente.post(url, content=img_bytes, headers={"Content-Type": tipo}, params=params)


def test_saude(cliente):
    r = cliente.get("/api/saude")
    assert r.status_code == 200 and r.json()["modelo_carregado"] is True


def test_analise_completa(cliente):
    r = enviar(cliente, it.para_bytes(it.ecg_sintetico()))
    assert r.status_code == 200
    j = r.json()
    assert j["qualidade"]["aprovada"] is True
    res = j["resultado"]
    assert res["classe"] in ["infarto", "batimento_anormal", "historico_infarto", "normal"]
    assert abs(sum(p["pontuacao"] for p in res["pontuacoes"]) - 1) < 1e-3
    assert j["mapa_calor_png"] and j["imagem_jpeg"]
    assert j["aviso"] == textos.AVISO_GERAL
    assert set(j["contexto_chat"]) == {"dados", "assinatura"}
    # O aviso de infarto aparece se, e só se, a classe prevista for infarto
    assert (res["aviso_infarto"] is not None) == (res["classe"] == "infarto")


def test_jpeg_e_rotacao(cliente):
    retrato = it.ecg_sintetico().rotate(90, expand=True)
    r = enviar(cliente, it.para_bytes(retrato, "JPEG"), tipo="image/jpeg", rotacao=90)
    assert r.status_code == 200 and r.json()["qualidade"]["aprovada"]


def test_imagem_ruim_nao_e_classificada(cliente):
    r = enviar(cliente, it.para_bytes(it.em_branco()))
    j = r.json()
    assert r.status_code == 200
    assert j["qualidade"]["aprovada"] is False and j["resultado"] is None and j["mapa_calor_png"] is None


def test_tipo_de_conteudo_recusado(cliente):
    r = enviar(cliente, b"abc", tipo="text/plain")
    assert r.status_code == 415


def test_arquivo_que_nao_e_imagem(cliente):
    r = enviar(cliente, b"nao sou imagem")
    assert r.status_code == 415 and r.json()["erro"] == "arquivo_invalido"


def test_arquivo_grande(cliente):
    r = enviar(cliente, b"0" * (config.MAX_BYTES + 10))
    assert r.status_code == 413


def test_recorte_invalido(cliente):
    r = enviar(cliente, it.para_bytes(it.ecg_sintetico()), recorte="a,b,c,d")
    assert r.status_code == 400


def test_sem_modelo_faz_so_qualidade(cliente_sem_modelo):
    r = enviar(cliente_sem_modelo, it.para_bytes(it.ecg_sintetico()))
    j = r.json()
    assert r.status_code == 200 and j["modelo_disponivel"] is False and j["resultado"] is None
    assert "Modelo não encontrado" in j["erro_modelo"]


def test_pdf(cliente):
    r = enviar(cliente, it.para_bytes(it.ecg_sintetico()), url="/api/relatorio")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF") and len(r.content) > 10_000


def test_pdf_de_imagem_recusada(cliente):
    r = enviar(cliente, it.para_bytes(it.em_branco()), url="/api/relatorio")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")


def test_limite_de_requisicoes(cliente, monkeypatch):
    monkeypatch.setattr(modulo_app.limite_analise, "por_minuto", 2)
    dados = it.para_bytes(it.em_branco())
    codigos = [enviar(cliente, dados).status_code for _ in range(3)]
    assert codigos == [200, 200, 429]


def test_cabecalhos_de_seguranca(cliente):
    r = cliente.get("/api/saude")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]


def test_chat_sem_chave(cliente, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    ctx = enviar(cliente, it.para_bytes(it.ecg_sintetico())).json()["contexto_chat"]
    r = cliente.post("/api/chat", json={"contexto": ctx, "pergunta": "O que é a onda P?"})
    assert r.status_code == 503


def test_chat_contexto_alterado(cliente, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    ctx = enviar(cliente, it.para_bytes(it.ecg_sintetico())).json()["contexto_chat"]
    import json
    dados = json.loads(ctx["dados"])
    dados["classe_prevista"] = "Normal" if dados["classe_prevista"] != "Normal" else "Infarto do miocárdio"
    ctx["dados"] = json.dumps(dados, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    r = cliente.post("/api/chat", json={"contexto": ctx, "pergunta": "Está tudo bem?"})
    assert r.status_code == 403


def test_chat_com_gemini_simulado(cliente, monkeypatch):
    """O Gemini é substituído por uma função falsa: confere o que SERIA enviado e a resposta."""
    monkeypatch.setattr(config, "GEMINI_API_KEY", "chave-falsa")
    enviado = {}

    def falso(contexto, pergunta, historico=None, cliente=None):
        enviado.update(chatbot.verificar(contexto))
        enviado["pergunta"] = pergunta
        return "Resposta de teste."

    monkeypatch.setattr(chatbot, "perguntar", falso)
    ctx = enviar(cliente, it.para_bytes(it.ecg_sintetico())).json()["contexto_chat"]
    r = cliente.post("/api/chat", json={"contexto": ctx, "pergunta": "O que significa?",
                                        "historico": [{"papel": "usuario", "texto": "oi"}]})
    assert r.status_code == 200 and r.json()["resposta"] == "Resposta de teste."
    assert enviado["classe_prevista"] is not None and enviado["pergunta"] == "O que significa?"


def test_frontend_servido(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
