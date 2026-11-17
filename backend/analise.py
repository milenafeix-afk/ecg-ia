"""Fluxo completo de uma análise: arquivo -> qualidade -> modelo -> mapa de calor -> resultado estruturado."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from datetime import datetime

from PIL import Image

from . import textos
from .modelo import ModeloECG, sobrepor_mapa
from .qualidade import Qualidade, aplicar_ajustes, avaliar_qualidade, carregar_imagem


@dataclass
class Analise:
    data: datetime
    qualidade: Qualidade
    modelo_disponivel: bool
    resultado: dict | None
    imagem: Image.Image              # imagem analisada (já girada/recortada e reduzida)
    mapa: Image.Image | None         # mapa de calor RGBA do mesmo tamanho


def _png_base64(img: Image.Image, formato: str = "PNG") -> str:
    buf = io.BytesIO()
    if formato == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=88)
    else:
        img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def resultado_estruturado(modelo: ModeloECG, prob, indice: int) -> dict:
    """O que o modelo respondeu, num formato simples (é isto que o chatbot recebe)."""
    classe = modelo.classes[indice]
    info = textos.CLASSES.get(classe, {"nome": modelo.nomes.get(classe, classe), "explicacao": ""})
    pontuacoes = sorted(
        ({"classe": c, "nome": textos.CLASSES.get(c, {}).get("nome", modelo.nomes.get(c, c)),
          "pontuacao": round(float(p), 4)} for c, p in zip(modelo.classes, prob)),
        key=lambda d: -d["pontuacao"])
    baixa = float(prob[indice]) < textos.LIMIAR_CONFIANCA_BAIXA
    return {
        "classe": classe,
        "nome": info["nome"],
        "pontuacao": round(float(prob[indice]), 4),
        "pontuacoes": pontuacoes,
        "confianca_baixa": baixa,
        "aviso_confianca": textos.CONFIANCA_BAIXA if baixa else None,
        "aviso_infarto": textos.AVISO_INFARTO if classe == "infarto" else None,
        "explicacao": info["explicacao"],
    }


def analisar(conteudo: bytes, modelo: ModeloECG | None, rotacao: int = 0,
             recorte: list[float] | None = None) -> Analise:
    img = carregar_imagem(conteudo)
    img = aplicar_ajustes(img, rotacao, recorte)
    qualidade = avaliar_qualidade(img)
    resultado, mapa = None, None
    imagem_saida = img
    if qualidade.aprovada and modelo is not None:
        prev = modelo.prever(img)
        resultado = resultado_estruturado(modelo, prev.probabilidades, prev.indice)
        imagem_saida, mapa = sobrepor_mapa(img, prev.cam)
    elif img.width > 1600:
        imagem_saida = img.resize((1600, round(img.height * 1600 / img.width)), Image.BILINEAR)
    return Analise(datetime.now().astimezone(), qualidade, modelo is not None, resultado, imagem_saida, mapa)


def para_json(a: Analise) -> dict:
    return {
        "aviso": textos.AVISO_GERAL,
        "data_analise": a.data.isoformat(timespec="seconds"),
        "qualidade": a.qualidade.para_json(),
        "modelo_disponivel": a.modelo_disponivel,
        "resultado": a.resultado,
        "imagem_jpeg": _png_base64(a.imagem, "JPEG"),
        "mapa_calor_png": _png_base64(a.mapa) if a.mapa is not None else None,
        "avisos_fixos": {
            "pontuacao": textos.AVISO_PONTUACAO,
            "mapa": textos.AVISO_MAPA,
        },
        "limitacoes": textos.LIMITACOES,
    }
