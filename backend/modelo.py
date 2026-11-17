"""
Inferência com ONNX Runtime na CPU (D4) e mapa de ativação por CAM clássico (D5).

O pré-processamento repete EXATAMENTE o do notebook 02 (célula 7): letterbox
(redimensiona mantendo a proporção, bilinear, completa com branco e centraliza),
divide por 255 e normaliza com a média e o desvio do ImageNet. Se o treino
mudar, este arquivo precisa mudar junto: os valores vêm de models/modelo_ecg.json.

CAM (Class Activation Map): a rede termina com média global + camada linear.
Por isso, a pontuação de uma classe c é a média, sobre todas as posições da
imagem, de  M_c(x, y) = soma_k  w_ck · A_k(x, y),  em que A_k são os 512 mapas
da última camada convolucional e w_ck os pesos da camada linear. M_c mostra
QUAIS regiões mais aumentaram a pontuação da classe c. Não mostra o PORQUÊ
clínico (ver limitações em textos.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class ModeloIndisponivel(Exception):
    pass


@dataclass
class Previsao:
    classes: list[str]
    probabilidades: np.ndarray      # softmax, soma 1
    cam: np.ndarray                 # mapa 0–1 do tamanho da imagem analisada (altura, largura)

    @property
    def indice(self) -> int:
        return int(np.argmax(self.probabilidades))

    @property
    def classe(self) -> str:
        return self.classes[self.indice]


def letterbox(img: Image.Image, largura: int, altura: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Igual ao notebook 02. Devolve também a caixa (x0, y0, x1, y1) onde a imagem ficou."""
    img = img.convert("RGB")
    escala = min(largura / img.width, altura / img.height)
    novo = (max(1, round(img.width * escala)), max(1, round(img.height * escala)))
    img = img.resize(novo, Image.BILINEAR)
    fundo = Image.new("RGB", (largura, altura), (255, 255, 255))
    x0, y0 = (largura - novo[0]) // 2, (altura - novo[1]) // 2
    fundo.paste(img, (x0, y0))
    return fundo, (x0, y0, x0 + novo[0], y0 + novo[1])


def _pesos_camada_linear(caminho_onnx: Path, nome_saida: str, n_classes: int) -> np.ndarray:
    """Lê do arquivo ONNX os pesos da camada linear final (matriz n_classes × canais)."""
    import onnx
    from onnx import numpy_helper

    grafo = onnx.load(str(caminho_onnx)).graph
    iniciais = {i.name: numpy_helper.to_array(i) for i in grafo.initializer}
    for no in grafo.node:
        if nome_saida in no.output and no.op_type == "Gemm":
            w = iniciais[no.input[1]]
            trans_b = next((a.i for a in no.attribute if a.name == "transB"), 0)
            w = w if trans_b else w.T
            if w.shape[0] != n_classes:
                raise ModeloIndisponivel("Pesos da camada final com formato inesperado.")
            return w.astype(np.float32)
    # Exportações diferentes podem trocar Gemm por MatMul + Add: procura a matriz pelo formato
    candidatos = [a for a in iniciais.values() if a.ndim == 2 and n_classes in a.shape]
    if len(candidatos) == 1:
        w = candidatos[0]
        return (w if w.shape[0] == n_classes else w.T).astype(np.float32)
    raise ModeloIndisponivel("Não foi possível localizar a camada linear final no ONNX (necessária para o CAM).")


class ModeloECG:
    def __init__(self, arq_onnx: Path, arq_meta: Path):
        import onnxruntime as ort

        if not arq_onnx.exists() or not arq_meta.exists():
            raise ModeloIndisponivel(
                f"Modelo não encontrado. Coloque {arq_onnx.name} e {arq_meta.name} na pasta {arq_onnx.parent}.")
        self.meta = json.loads(arq_meta.read_text(encoding="utf-8"))
        ent = self.meta["entrada"]
        self.classes: list[str] = self.meta["classes"]
        self.nomes: dict[str, str] = self.meta["nomes"]
        self.largura, self.altura = int(ent["largura"]), int(ent["altura"])
        self.media = np.array(ent["media"], dtype=np.float32).reshape(3, 1, 1)
        self.desvio = np.array(ent["desvio"], dtype=np.float32).reshape(3, 1, 1)
        self.nome_entrada = ent.get("nome", "imagem")

        opcoes = ort.SessionOptions()
        opcoes.intra_op_num_threads = 2      # computador com 4 GB de RAM: poucos threads
        opcoes.enable_mem_pattern = False
        self.sessao = ort.InferenceSession(str(arq_onnx), opcoes, providers=["CPUExecutionProvider"])
        self.pesos = _pesos_camada_linear(arq_onnx, "logits", len(self.classes))

    def preprocessar(self, img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        caixa_img, caixa = letterbox(img, self.largura, self.altura)
        x = np.asarray(caixa_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.media) / self.desvio
        return x[None].astype(np.float32), caixa

    def prever(self, img: Image.Image) -> Previsao:
        x, caixa = self.preprocessar(img)
        logits, mapa = self.sessao.run(["logits", "mapa"], {self.nome_entrada: x})
        logits = logits[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        prob = e / e.sum()

        c = int(np.argmax(prob))
        cam = np.tensordot(self.pesos[c], mapa[0], axes=1)       # (h, w) da última camada
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam.astype(np.float32), (self.largura, self.altura), interpolation=cv2.INTER_LINEAR)
        x0, y0, x1, y1 = caixa
        cam = cam[y0:y1, x0:x1]                                   # tira a borda branca do letterbox
        cam = cv2.resize(cam, img.size, interpolation=cv2.INTER_LINEAR)
        if cam.max() > 0:
            cam = cam / cam.max()
        return Previsao(self.classes, prob, cam)


def sobrepor_mapa(img: Image.Image, cam: np.ndarray, largura_max: int = 1600) -> tuple[Image.Image, Image.Image]:
    """
    Devolve (imagem analisada reduzida, mapa de calor RGBA do mesmo tamanho).
    O mapa é transparente onde a ativação é baixa, para o traçado continuar visível.
    """
    if img.width > largura_max:
        novo = (largura_max, round(img.height * largura_max / img.width))
        img = img.resize(novo, Image.BILINEAR)
    cam = cv2.resize(cam, img.size, interpolation=cv2.INTER_LINEAR)
    cores = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cores = cv2.cvtColor(cores, cv2.COLOR_BGR2RGB)
    alfa = (np.clip(cam, 0, 1) ** 1.5 * 200).astype(np.uint8)
    rgba = np.dstack([cores, alfa])
    return img, Image.fromarray(rgba, "RGBA")


def compor(img: Image.Image, mapa_rgba: Image.Image) -> Image.Image:
    """Imagem com o mapa de calor aplicado (usada no PDF)."""
    base = img.convert("RGBA")
    return Image.alpha_composite(base, mapa_rgba.resize(base.size)).convert("RGB")
