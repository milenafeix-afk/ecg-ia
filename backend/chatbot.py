"""
Chatbot contextual com o Gemini (D6, D26, D27).

O que é enviado ao Gemini: SOMENTE o resultado estruturado da análise (classe,
pontuações, avisos de qualidade), a pergunta e as últimas mensagens da conversa.
Nunca a imagem. E-mails, CPFs e telefones digitados são mascarados antes do envio.

O contexto vem do navegador assinado com HMAC (uma "assinatura" calculada com uma
chave secreta que só o servidor conhece). Se alguém alterar o resultado no
navegador, a assinatura não confere e a pergunta é recusada. Assim o servidor não
precisa guardar resultados, e o chatbot não recebe uma classificação inventada.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets

import httpx

from . import config, textos

_CHAVE = secrets.token_bytes(32)   # nova a cada vez que o servidor inicia


class ErroChat(Exception):
    def __init__(self, mensagem: str, status: int = 400):
        super().__init__(mensagem)
        self.mensagem = mensagem
        self.status = status


# ------------------------------------------------------------ assinatura

def _assinatura(texto: str) -> str:
    return base64.urlsafe_b64encode(hmac.new(_CHAVE, texto.encode("utf-8"), hashlib.sha256).digest()).decode("ascii")


def assinar(dados: dict) -> dict:
    """
    Assina o TEXTO JSON (e não o objeto): o navegador devolve o texto intacto.
    Se fosse o objeto, o JavaScript poderia reescrever números (1.0 vira 1) e a assinatura não conferiria.
    """
    texto = json.dumps(dados, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"dados": texto, "assinatura": _assinatura(texto)}


def verificar(contexto: dict) -> dict:
    try:
        texto, recebida = contexto["dados"], contexto["assinatura"]
        if not isinstance(texto, str) or not isinstance(recebida, str):
            raise TypeError
        esperada = _assinatura(texto)
    except (KeyError, TypeError, ValueError):
        raise ErroChat("Contexto da análise ausente ou inválido.")
    if not hmac.compare_digest(esperada, recebida):
        raise ErroChat("O contexto da análise não confere (foi alterado ou o servidor foi reiniciado). "
                       "Analise a imagem de novo.", 403)
    return json.loads(texto)


def contexto_da_analise(resultado: dict | None, qualidade: dict, data: str) -> dict:
    """Só o essencial, sem imagem e sem nenhum dado pessoal."""
    dados = {
        "data_analise": data,
        "qualidade_aprovada": qualidade["aprovada"],
        "avisos_qualidade": [a["mensagem"] for a in qualidade["avisos"]],
        "problemas_qualidade": [p["mensagem"] for p in qualidade["problemas"]],
        "classe_prevista": resultado["nome"] if resultado else None,
        "pontuacoes": {p["nome"]: p["pontuacao"] for p in resultado["pontuacoes"]} if resultado else None,
        "confianca_baixa": resultado["confianca_baixa"] if resultado else None,
    }
    return assinar(dados)


# ------------------------------------------------------------ privacidade

_PADROES = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[e-mail removido]"),
    (re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"), "[CPF removido]"),
    (re.compile(r"(\+?55\s?)?\(?\d{2}\)?\s?9?\d{4}[-\s]?\d{4}\b"), "[telefone removido]"),
]


def mascarar(texto: str) -> str:
    for padrao, troca in _PADROES:
        texto = padrao.sub(troca, texto)
    return texto


# ------------------------------------------------------------ Gemini

INSTRUCOES = f"""Você é o assistente educacional de um trabalho acadêmico (IFSC) que classifica imagens de ECG com IA.
Responda em português do Brasil, de forma curta (no máximo 3 parágrafos curtos), simples e didática.

Regras obrigatórias:
1. Você NÃO dá diagnóstico, NÃO indica tratamento, remédio, exame ou conduta médica. Se pedirem, diga que não pode e que isso cabe a um profissional de saúde.
2. Use SOMENTE o resultado da análise fornecido abaixo. Nunca invente outra classificação, medida (frequência cardíaca, intervalos, segmento ST) ou detalhe da imagem: você NÃO vê a imagem.
3. Explique que as porcentagens são pontuações do modelo, não probabilidades reais da doença.
4. SOMENTE se a pessoa disser que está com sintomas agora (dor no peito, falta de ar, desmaio), diga para procurar atendimento de emergência (SAMU 192) e não esperar pela ferramenta. Se ela não relatar sintomas, não fale de emergência.
5. Pode explicar conceitos gerais de ECG (derivações, ondas P, QRS e T, o que é infarto) em linguagem simples.
6. Lembre, quando fizer sentido, as limitações: {" ".join(textos.LIMITACOES)}
7. Não peça nem comente dados pessoais.

Aviso fixo do sistema: {textos.AVISO_GERAL}"""


def montar_pedido(dados: dict, pergunta: str, historico: list[dict]) -> dict:
    conteudos = []
    for m in historico[-config.CHAT_MAX_HISTORICO:]:
        papel = "model" if m.get("papel") == "assistente" else "user"
        texto = mascarar(str(m.get("texto", ""))[:1500])
        if texto.strip():
            conteudos.append({"role": papel, "parts": [{"text": texto}]})
    conteudos.append({"role": "user", "parts": [{"text": mascarar(pergunta)}]})
    contexto = "Resultado da análise (dados estruturados, sem imagem):\n" + json.dumps(dados, ensure_ascii=False, indent=1)
    return {
        "systemInstruction": {"parts": [{"text": INSTRUCOES + "\n\n" + contexto}]},
        "contents": conteudos,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 700},
    }


def perguntar(contexto: dict, pergunta: str, historico: list[dict] | None = None,
              cliente: httpx.Client | None = None) -> str:
    pergunta = (pergunta or "").strip()
    if not pergunta:
        raise ErroChat("Escreva uma pergunta.")
    if len(pergunta) > config.CHAT_MAX_PERGUNTA:
        raise ErroChat(f"A pergunta passa de {config.CHAT_MAX_PERGUNTA} caracteres.")
    dados = verificar(contexto)
    if not config.GEMINI_API_KEY:
        raise ErroChat("O chatbot não está configurado: falta a GEMINI_API_KEY no arquivo .env.", 503)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent"
    pedido = montar_pedido(dados, pergunta, historico or [])
    fechar = cliente is None
    cliente = cliente or httpx.Client(timeout=config.GEMINI_TIMEOUT_S)
    try:
        r = cliente.post(url, json=pedido, headers={"x-goog-api-key": config.GEMINI_API_KEY})
    except httpx.HTTPError:
        raise ErroChat("Não foi possível falar com o Gemini (sem internet ou tempo esgotado).", 502)
    finally:
        if fechar:
            cliente.close()
    if r.status_code == 429:
        raise ErroChat("Limite do plano gratuito do Gemini atingido. Tente de novo em alguns minutos.", 429)
    if r.status_code != 200:
        raise ErroChat(f"O Gemini recusou o pedido (código {r.status_code}). Confira a chave e o modelo no .env.", 502)
    try:
        partes = r.json()["candidates"][0]["content"]["parts"]
        texto = "".join(p.get("text", "") for p in partes).strip()
    except (KeyError, IndexError, ValueError, TypeError):
        texto = ""
    if not texto:
        raise ErroChat("O Gemini não devolveu resposta. Reformule a pergunta.", 502)
    return texto
