"""
Imagens SINTÉTICAS usadas só nos testes automáticos.

Não são dados reais nem da base: o ECG é desenhado pelo gerador do projeto
(training/ecg_render.py) a partir de um sinal artificial (batimentos feitos
com curvas gaussianas). Servem para testar o controle de qualidade e a API
sem precisar da base de dados na máquina local.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from ecg_render import RenderConfig, render_ecg  # noqa: E402

DERIVACOES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def sinal_artificial(fs: int = 500, duracao: float = 10.0, fc: float = 72.0, semente: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semente)
    t = np.arange(int(fs * duracao)) / fs
    periodo = 60.0 / fc
    sinal = np.zeros((t.size, 12))
    for k in range(12):
        amp = rng.uniform(0.5, 1.5) * (-1 if k == 3 else 1)
        for b in np.arange(0.3, duracao, periodo):
            sinal[:, k] += 0.12 * amp * np.exp(-((t - b + 0.16) / 0.025) ** 2)   # onda P
            sinal[:, k] += amp * np.exp(-((t - b) / 0.012) ** 2)                 # QRS
            sinal[:, k] += 0.25 * amp * np.exp(-((t - b - 0.28) / 0.05) ** 2)    # onda T
    return sinal


def ecg_sintetico(px_por_mm: float = 5.0, semente: int = 0) -> Image.Image:
    bgr = render_ecg(sinal_artificial(semente=semente), 500, DERIVACOES, RenderConfig(px_per_mm=px_por_mm))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def para_bytes(img: Image.Image, formato: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=formato)
    return buf.getvalue()


def em_branco(w: int = 1350, h: int = 900) -> Image.Image:
    return Image.new("RGB", (w, h), (255, 255, 255))


def ruido(w: int = 1350, h: int = 900, semente: int = 0) -> Image.Image:
    rng = np.random.default_rng(semente)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def desfocada(img: Image.Image) -> Image.Image:
    return Image.fromarray(cv2.GaussianBlur(np.asarray(img), (0, 0), 9))


def escura(img: Image.Image) -> Image.Image:
    return Image.fromarray((np.asarray(img) * 0.15).astype(np.uint8))


def foto_cartao(semente: int = 0, clara: bool = False) -> Image.Image:
    """
    Imagem que NÃO é ECG, parecida com um cartão de foto: fundo claro, uma "foto" (textura colorida suave),
    enfeites redondos e texto. Serve para testar se o controle de qualidade recusa o que não é ECG.
    """
    from PIL import ImageDraw
    rng = np.random.default_rng(semente)
    W, H = 2000, 1400
    base = np.full((H, W, 3), (245, 240, 230), np.uint8)
    pequena = rng.integers(0, 255, (H // 40, W // 40, 3), dtype=np.uint8)
    textura = cv2.resize(pequena, (W, H), interpolation=cv2.INTER_CUBIC)
    base[150:1100, 300:1700] = (textura[150:1100, 300:1700] * 0.8).astype(np.uint8)
    img = Image.fromarray(base)
    d = ImageDraw.Draw(img)
    for _ in range(12):
        cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H))
        d.ellipse([cx, cy, cx + 80, cy + 80], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    d.text((800, 1200), "Turma 2026", fill=(60, 90, 60))
    if clara:
        arr = np.asarray(img).copy()
        arr[arr.sum(axis=2) > 600] = 255
        img = Image.fromarray(arr)
    return img


def com_bordas(img: Image.Image, borda: int = 250) -> Image.Image:
    """ECG sobre um fundo cinza-escuro, como uma foto sobre a mesa."""
    fundo = Image.new("RGB", (img.width + 2 * borda, img.height + 2 * borda), (90, 80, 70))
    fundo.paste(img, (borda, borda))
    return fundo
