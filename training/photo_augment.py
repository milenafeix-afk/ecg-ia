"""
Degradações que imitam uma fotografia de celular de um ECG impresso.

Objetivo: reduzir a diferença entre as imagens sintéticas (limpas) e as
fotos reais. Cada função recebe uma imagem BGR uint8 e um gerador
aleatório, para que os experimentos sejam reproduzíveis com uma semente.

Regra contra atalhos: os parâmetros são sorteados SEM olhar o rótulo do
exame. Se imagens com uma alteração fossem sistematicamente mais escuras,
por exemplo, o modelo poderia aprender o brilho em vez do ECG.
"""

from __future__ import annotations

import cv2
import numpy as np


def perspective(img, rng, max_shift=0.04, return_matrix=False):
    """
    Inclinação leve da câmera: cada canto do papel se move até 4% do
    tamanho, sempre PARA DENTRO. Assim nenhum trecho do traçado sai do
    quadro (uma versão anterior cortava o início de DI, DII e DIII).
    A área que sobra recebe uma cor neutra, como a mesa em volta do papel.
    """
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    inward = np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    jitter = rng.uniform(0, max_shift, size=(4, 2)) * [w, h] * inward
    dst = np.float32(src + jitter)
    m = cv2.getPerspectiveTransform(src, dst)
    fundo = tuple(int(c) for c in rng.integers(60, 200, size=3))
    out = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT,
                              borderValue=fundo)
    return (out, m) if return_matrix else out


def rotate(img, rng, max_deg=3.0):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-max_deg, max_deg), 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def uneven_lighting(img, rng, strength=0.35):
    """Sombra/gradiente de luz: multiplica por um plano inclinado."""
    h, w = img.shape[:2]
    gx, gy = rng.uniform(-1, 1, size=2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    plane = gx * (xx / w - 0.5) + gy * (yy / h - 0.5)
    factor = 1.0 - strength * rng.uniform(0.3, 1.0) * (plane - plane.min()) / (np.ptp(plane) + 1e-6)
    out = img.astype(np.float32) * factor[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def color_cast(img, rng, max_cast=20):
    """Balanço de branco imperfeito: desloca cada canal de cor."""
    cast = rng.integers(-max_cast, max_cast + 1, size=3)
    return np.clip(img.astype(np.int16) + cast, 0, 255).astype(np.uint8)


def blur(img, rng, max_sigma=1.2):
    sigma = rng.uniform(0.2, max_sigma)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def sensor_noise(img, rng, max_std=8.0):
    noise = rng.normal(0, rng.uniform(1.0, max_std), size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg(img, rng, q_min=35, q_max=90):
    """Compressão JPEG, como em fotos enviadas por aplicativos."""
    q = int(rng.integers(q_min, q_max + 1))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


PIPELINE = [perspective, rotate, uneven_lighting, color_cast, blur, sensor_noise, jpeg]


def photo_like(img, rng, p=0.8):
    """Aplica cada degradação com probabilidade p, sempre na mesma ordem."""
    out = img
    for fn in PIPELINE:
        if rng.random() < p:
            out = fn(out, rng)
    return out
