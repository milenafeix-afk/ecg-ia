"""Relatório em PDF com fpdf2 (D13, D28). Gerado em memória: nada é gravado em disco."""

from __future__ import annotations

import io
import json

from fpdf import FPDF
from PIL import Image

from . import config, textos
from .analise import Analise
from .modelo import compor


def _jpeg(img: Image.Image, largura_max: int = 1400) -> io.BytesIO:
    """JPEG em memória: deixa o PDF bem menor do que embutir a imagem sem compressão."""
    if img.width > largura_max:
        img = img.resize((largura_max, round(img.height * largura_max / img.width)), Image.BILINEAR)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return buf

_TROCAS = {"—": "-", "–": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "≥": ">=", "≤": "<=", "×": "x", "…": "..."}


def _t(texto: str) -> str:
    """As fontes padrão do PDF só têm o alfabeto latino-1 (que inclui os acentos do português)."""
    for a, b in _TROCAS.items():
        texto = texto.replace(a, b)
    return texto.encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(110, 90, 80)
        self.multi_cell(0, 3.5, _t(textos.AVISO_GERAL + f"  Página {self.page_no()}."), align="C", new_x="LMARGIN", new_y="NEXT")


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%".replace(".", ",")


def _metricas_teste() -> dict | None:
    try:
        return json.loads(config.ARQ_RESULTADO_TESTE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def gerar_pdf(a: Analise) -> bytes:
    pdf = _PDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(15, 14, 15)
    pdf.add_page()
    largura = pdf.w - 30
    vinho, texto = (140, 28, 36), (45, 35, 30)

    def titulo(s, tam=12):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", tam)
        pdf.set_text_color(*vinho)
        pdf.multi_cell(0, 6, _t(s), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*texto)

    def paragrafo(s, tam=9.5, estilo=""):
        pdf.set_font("Helvetica", estilo, tam)
        pdf.multi_cell(0, 4.8, _t(s), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*vinho)
    pdf.cell(0, 9, _t("Relatório de análise de imagem de ECG"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*texto)
    pdf.cell(0, 5, _t(f"Data da análise: {a.data.strftime('%d/%m/%Y %H:%M')}  |  "
                      "Projeto acadêmico - Projetos de Inovação com IA (IFSC)"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_fill_color(248, 236, 222)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.multi_cell(0, 5, _t("AVISO: " + textos.AVISO_GERAL), fill=True, border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    titulo("Imagem analisada")
    alt = largura * a.imagem.height / a.imagem.width
    pdf.image(_jpeg(a.imagem), w=largura, h=alt)

    r = a.resultado
    titulo("Resultado")
    if r is None:
        if not a.qualidade.aprovada:
            paragrafo("A imagem foi recusada no controle de qualidade e não foi classificada:")
            for p in a.qualidade.problemas:
                paragrafo("- " + p["mensagem"])
        else:
            paragrafo("O modelo de IA não estava disponível no servidor; a imagem não foi classificada.")
    else:
        paragrafo(f"Classe com maior pontuação: {r['nome']} ({_pct(r['pontuacao'])}).", 11, "B")
        if r["aviso_infarto"]:
            pdf.set_text_color(*vinho)
            paragrafo(r["aviso_infarto"], 9.5, "B")
            pdf.set_text_color(*texto)
        if r["aviso_confianca"]:
            paragrafo(r["aviso_confianca"], 9.5, "I")

        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(80, 6, _t("Classe"), border="B")
        pdf.cell(30, 6, _t("Pontuação"), border="B", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        for p in r["pontuacoes"]:
            pdf.cell(80, 6, _t(p["nome"]))
            pdf.cell(30, 6, _pct(p['pontuacao']), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        paragrafo(textos.AVISO_PONTUACAO, 8.5, "I")

        titulo("O que esta classe significa")
        paragrafo(r["explicacao"])

        if a.mapa is not None:
            titulo("Mapa de ativação (CAM)")
            composta = compor(a.imagem, a.mapa)
            alt = largura * composta.height / composta.width
            if pdf.get_y() + alt > pdf.h - 25:
                pdf.add_page()
            pdf.image(_jpeg(composta), w=largura, h=alt)
            pdf.ln(1)
            paragrafo(textos.AVISO_MAPA, 8.5, "I")

    if a.qualidade.avisos:
        titulo("Avisos do controle de qualidade")
        for av in a.qualidade.avisos:
            paragrafo("- " + av["mensagem"], 9)

    m = _metricas_teste()
    if m:
        titulo("Desempenho do modelo no conjunto de teste")
        valores = (m.get("matriz_confusao") or {}).get("valores")
        if valores and m.get("n_teste"):
            acertos = sum(linha[i] for i, linha in enumerate(valores))
            acuracia = f"{_pct(acertos / m['n_teste'])} ({acertos} de {m['n_teste']})"
        else:
            acuracia = _pct(m.get("acuracia", 0))
        paragrafo(f"Imagens de teste: {m.get('n_teste')}  |  acurácia: {acuracia}  |  "
                  f"F1 macro: {m.get('f1_macro', 0):.3f}. O teste é pequeno: os números variam muito com poucas imagens.", 9)
        for c, v in m.get("por_classe", {}).items():
            ic = v.get("sensibilidade_IC95_wilson") or [None, None]
            ic_txt = f" (IC 95%: {ic[0]:.2f}-{ic[1]:.2f})" if ic[0] is not None else ""
            nome = textos.CLASSES.get(c, {}).get("nome", c)
            paragrafo(f"- {nome}: n = {v.get('n')}, precisão {v.get('precisao', 0):.2f}, "
                      f"sensibilidade {v.get('sensibilidade', 0):.2f}{ic_txt}", 9)

    titulo("Limitações")
    for lim in textos.LIMITACOES:
        paragrafo("- " + lim, 9)
    paragrafo("Base de dados: Kaggle kanishkarathore1604/ecg-image (CC BY-NC 4.0), cópia da base de imagens de "
              "ECG de Khan et al. (Mendeley Data).", 8.5, "I")
    return bytes(pdf.output())
