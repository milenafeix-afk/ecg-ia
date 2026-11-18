"""
Etapa 4: validação do arquivo e controle de qualidade da imagem (D24, D25).

Tudo acontece em memória: nenhuma imagem é gravada em disco nem registrada em log.

O controle de qualidade usa regras simples, sem IA. Cada regra mede algo
que dá para explicar na apresentação:
  - brilho e contraste: média e desvio-padrão dos tons de cinza;
  - nitidez: variância do Laplaciano (o Laplaciano realça bordas; uma
    imagem borrada tem poucas bordas e, portanto, variância baixa);
  - traçado: fração de pixels escuros e pouco coloridos (tinta preta);
  - faixas: quantas faixas horizontais com traçado existem. Um ECG de
    12 derivações no layout 3×4 tem 3 faixas + a tira de ritmo;
  - grade: se o papel milimetrado aparece como um padrão repetido.

[HIPÓTESE] Os limites abaixo foram ajustados com imagens sintéticas.
Precisam ser calibrados com imagens reais da base (PENDENTE em D24).
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config

# Limites (ver docstring). Mudar aqui muda o comportamento em todo o sistema.
LIMITES = {
    "brilho_min": 60.0,
    "contraste_min": 12.0,
    "nitidez_rejeita": 15.0,
    "nitidez_aviso": 50.0,
    "tracado_min": 0.002,
    "tracado_max": 0.30,
    "faixas_min": 3,
    "faixas_esperadas": 4,
    "largura_recomendada": 1200,
    "proporcao_min": 1.2,
    "proporcao_max": 1.75,
    "grade_razao_min": 15.0,   # ruído aleatório dá ~10; imagens reais da base, 20–134 (D31)
    # "Estilo da base" (D34): a imagem precisa se parecer com as 491 imagens reais da base.
    # Valores medidos nelas (caderno 03): brilho 236–243, traçado 1,7–3,4%, sempre 4 faixas,
    # quadro rosa do papel milimetrado sempre presente. Os limites deixam uma margem.
    "estilo_brilho_min": 200.0,
    "estilo_tracado_max": 0.08,
    "faixas_max": 5,
}

LARGURA_ANALISE = 1200  # a qualidade é medida numa cópia reduzida, por velocidade


class ErroImagem(Exception):
    """Arquivo recusado antes do controle de qualidade (tipo, tamanho, pixels)."""

    def __init__(self, codigo: str, mensagem: str, status: int = 400):
        super().__init__(mensagem)
        self.codigo = codigo
        self.mensagem = mensagem
        self.status = status


@dataclass
class Qualidade:
    aprovada: bool
    problemas: list[dict] = field(default_factory=list)
    avisos: list[dict] = field(default_factory=list)
    medidas: dict = field(default_factory=dict)
    sugestao_recorte: list[float] | None = None
    area_ecg: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

    def para_json(self) -> dict:
        return {
            "aprovada": self.aprovada,
            "problemas": self.problemas,
            "avisos": self.avisos,
            "medidas": self.medidas,
            "sugestao_recorte": self.sugestao_recorte,
            "area_ecg": self.area_ecg,
        }


# ---------------------------------------------------------------- arquivo

def carregar_imagem(conteudo: bytes) -> Image.Image:
    """Valida tipo, tamanho e número de pixels e devolve a imagem em RGB."""
    if not conteudo:
        raise ErroImagem("arquivo_vazio", "O arquivo enviado está vazio.")
    if len(conteudo) > config.MAX_BYTES:
        raise ErroImagem("arquivo_grande",
                         f"O arquivo passa de {config.MAX_BYTES // (1024 * 1024)} MB.", 413)
    Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(conteudo)) as teste:
                formato = teste.format
                teste.verify()  # confere a estrutura do arquivo sem decodificar tudo
            img = Image.open(io.BytesIO(conteudo))
            if formato not in config.FORMATOS_ACEITOS:
                raise ErroImagem("formato_invalido", "Envie uma imagem PNG ou JPEG.", 415)
            largura, altura = img.size
            if largura * altura > config.MAX_PIXELS:
                raise ErroImagem("pixels_demais", "A imagem tem pixels demais (limite de 30 megapixels).", 413)
            img.load()
    except ErroImagem:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ErroImagem("pixels_demais", "A imagem tem pixels demais (limite de 30 megapixels).", 413)
    except Exception:
        raise ErroImagem("arquivo_invalido",
                         "Não foi possível ler o arquivo como imagem. Envie um PNG ou JPEG válido.", 415)

    img = ImageOps.exif_transpose(img)  # fotos de celular guardam a rotação no EXIF
    # Lado maior e lado menor, para aceitar também uma imagem em pé (o controle pede para girar)
    if max(img.size) < config.MIN_LARGURA or min(img.size) < config.MIN_ALTURA:
        raise ErroImagem("resolucao_baixa",
                         f"Resolução muito baixa ({img.width}×{img.height}). "
                         f"O mínimo é {config.MIN_LARGURA}×{config.MIN_ALTURA} pixels.")
    return img.convert("RGB")


def aplicar_ajustes(img: Image.Image, rotacao: int = 0,
                    recorte: list[float] | None = None) -> Image.Image:
    """Rotação em múltiplos de 90° (sentido horário) e recorte opcional (frações 0–1)."""
    if rotacao not in (0, 90, 180, 270):
        raise ErroImagem("rotacao_invalida", "A rotação deve ser 0, 90, 180 ou 270 graus.")
    if rotacao:
        img = img.rotate(-rotacao, expand=True)
    if recorte is not None:
        if len(recorte) != 4:
            raise ErroImagem("recorte_invalido", "O recorte deve ter 4 valores (x0, y0, x1, y1).")
        x0, y0, x1, y1 = (float(v) for v in recorte)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ErroImagem("recorte_invalido", "Recorte fora da imagem.")
        if (x1 - x0) < 0.2 or (y1 - y0) < 0.2:
            raise ErroImagem("recorte_invalido", "Recorte pequeno demais (mínimo de 20% da largura e da altura).")
        w, h = img.size
        img = img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    return img


# ---------------------------------------------------------------- medidas

def _reduzir(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    if w > LARGURA_ANALISE:
        novo_h = max(1, round(h * LARGURA_ANALISE / w))
        arr = cv2.resize(arr, (LARGURA_ANALISE, novo_h), interpolation=cv2.INTER_AREA)
    return arr


def _mascara_tracado(rgb: np.ndarray) -> np.ndarray:
    """Pixels escuros e pouco saturados: tinta preta/cinza (a grade rosa ou vermelha fica de fora)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (cinza < 110) & (hsv[..., 1] < 90)


def _linhas_longas(mascara: np.ndarray, eixo: int, fracao: float) -> list[int]:
    """Posições das linhas retas longas (horizontais se eixo=0, verticais se eixo=1) de uma máscara."""
    H, W = mascara.shape
    m = mascara.astype(np.uint8)
    # Primeiro fecha pequenas falhas na linha (onde o traçado ou um texto passa por cima)
    fecha = (max(3, W // 40), 1) if eixo == 0 else (1, max(3, H // 40))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones(fecha[::-1], np.uint8))
    kernel = (max(15, int(W * fracao)), 1) if eixo == 0 else (1, max(15, int(H * fracao)))
    longas = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(kernel[::-1], np.uint8))
    idx = np.flatnonzero(longas.any(axis=1 if eixo == 0 else 0))
    if idx.size == 0:
        return []
    grupos = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
    linhas: list[int] = []
    for g in grupos:
        # Grupo estreito = uma linha. Grupo largo = região de grade densa (linhas "grudadas"): vale pelas duas bordas.
        linhas.extend([int(g.mean())] if g[-1] - g[0] < 6 else [int(g[0]), int(g[-1])])
    return linhas


def _limites(linhas: list[int], n: int, tinta: np.ndarray) -> tuple[int, int]:
    """
    Início e fim da área a partir das linhas da borda. Com uma linha só (imagem cortada), a área vai
    até a beirada do lado que tem mais traçado (`tinta` = quantidade de traçado em cada posição).
    """
    if len(linhas) >= 2:
        a, b = min(linhas), max(linhas)
    elif len(linhas) == 1:
        l = linhas[0]
        a, b = (l, n) if tinta[l:].sum() >= tinta[:l].sum() else (0, l)
    else:
        a, b = 0, n
    return (a, b) if b - a >= 0.2 * n else (0, n)


def _area_grade(rgb: np.ndarray, tracado: np.ndarray) -> tuple[int, int, int, int, bool]:
    """
    Retângulo (x0, y0, x1, y1), em pixels, da área do traçado: o quadro rosa do papel milimetrado.
    Nas imagens da base, o cabeçalho (ID, textos e uma linha dupla grossa) fica FORA desse quadro.
    O último valor diz se o quadro foi encontrado (pelo menos 1 linha rosa horizontal longa e 2 verticais).
    Sem quadro rosa visível, a área é a imagem inteira.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rosa = (hsv[..., 1] >= 20) & ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 160)) & (hsv[..., 2] >= 150)
    H, W = rosa.shape
    horizontais = _linhas_longas(rosa, 0, 0.5)
    verticais = _linhas_longas(rosa, 1, 0.3)
    y0, y1 = _limites(horizontais, H, tracado.sum(axis=1))
    x0, x1 = _limites(verticais, W, tracado.sum(axis=0))
    return x0, y0, x1, y1, len(horizontais) >= 1 and len(verticais) >= 2


def _contar_faixas(tracado: np.ndarray) -> int:
    """
    Conta as faixas horizontais de traçado (cada linha de derivações forma uma faixa).
    Cada faixa aparece como um "pico" no perfil vertical de tinta; conta os picos fortes e bem separados.
    """
    h = tracado.shape[0]
    perfil = tracado.mean(axis=1)
    janela = max(3, h // 60)
    perfil = np.convolve(perfil, np.ones(janela) / janela, mode="same")
    if perfil.max() <= 0.003:
        return 0
    # Uma faixa precisa se destacar do "fundo" (o espaço vazio entre as faixas). Num ECG o fundo é
    # quase zero; numa imagem de ruído, a tinta é igual em todas as alturas e nenhum pico se destaca.
    fundo = float(np.percentile(perfil, 20))
    minimo = max(0.003, 0.3 * perfil.max(), 3 * fundo)
    distancia = max(3, h // 8)
    aceitos: list[int] = []
    for i in np.argsort(perfil)[::-1]:
        if perfil[i] < minimo:
            break
        if all(abs(int(i) - a) >= distancia for a in aceitos):
            aceitos.append(int(i))
    return len(aceitos)


def _razao_grade(rgb: np.ndarray, tracado: np.ndarray) -> float:
    """Força do padrão periódico (grade) no perfil horizontal, via transformada de Fourier."""
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    papel = np.where(tracado, np.median(cinza), cinza)   # ignora o traçado
    perfil = papel.mean(axis=0)
    lento = np.convolve(np.pad(perfil, 15, mode="edge"), np.ones(31) / 31, mode="valid")
    perfil = perfil - lento                                # remove variações lentas
    espectro = np.abs(np.fft.rfft(perfil)) ** 2
    freqs = np.fft.rfftfreq(len(perfil))
    banda = (freqs > 1 / 60) & (freqs < 1 / 3)          # períodos de 3 a 60 px
    if banda.sum() < 5:
        return 0.0
    valores = espectro[banda]
    if valores.max() < 1e-6:   # perfil liso (ex.: imagem em branco): não há grade
        return 0.0
    return float(valores.max() / (np.median(valores) + 1e-9))


def _area_conteudo(rgb: np.ndarray) -> list[float] | None:
    """Retângulo do papel do ECG (a maior região clara), em frações; None se a imagem já é só o papel."""
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    papel = (cinza > 170).astype(np.uint8)
    k = max(5, rgb.shape[1] // 60)
    papel = cv2.morphologyEx(papel, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(papel)
    if n <= 1:
        return None
    maior = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[maior, :4]
    H, W = cinza.shape
    if (w * h) / (W * H) > 0.92 or (w / W) < 0.3 or (h / H) < 0.3:
        return None
    return [round(float(v), 4) for v in (x / W, y / H, (x + w) / W, (y + h) / H)]


def avaliar_qualidade(img: Image.Image) -> Qualidade:
    L = LIMITES
    rgb = _reduzir(img)
    sugestao = _area_conteudo(rgb)
    if sugestao is not None:   # mede só dentro do papel, para o fundo da foto não atrapalhar
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = sugestao
        rgb = rgb[round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)]
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tracado = _mascara_tracado(rgb)
    largura, altura = img.size
    gx0, gy0, gx1, gy1, tem_quadro = _area_grade(rgb, tracado)   # as faixas são contadas só dentro do quadro do traçado

    medidas = {
        "largura": largura,
        "altura": altura,
        "brilho": round(float(cinza.mean()), 1),
        "contraste": round(float(cinza.std()), 1),
        "nitidez": round(float(cv2.Laplacian(cinza, cv2.CV_64F).var()), 1),
        "fracao_tracado": round(float(tracado.mean()), 4),
        "faixas": _contar_faixas(tracado[gy0:gy1, gx0:gx1]),
        "grade": round(_razao_grade(rgb, tracado), 1),
    }
    # Área do traçado em frações da imagem inteira (usada na navegação por derivações)
    h_r, w_r = rgb.shape[:2]
    sx0, sy0, sx1, sy1 = sugestao or [0.0, 0.0, 1.0, 1.0]
    area_ecg = [round(float(v), 4) for v in (
        sx0 + (sx1 - sx0) * gx0 / w_r, sy0 + (sy1 - sy0) * gy0 / h_r,
        sx0 + (sx1 - sx0) * gx1 / w_r, sy0 + (sy1 - sy0) * gy1 / h_r)]
    problemas, avisos = [], []

    def problema(codigo, msg):
        problemas.append({"codigo": codigo, "mensagem": msg})

    def aviso(codigo, msg):
        avisos.append({"codigo": codigo, "mensagem": msg})

    if altura > largura * 1.05:
        problema("retrato", "A imagem está em pé (retrato). O ECG deve estar deitado (paisagem): use os botões de girar.")
    if medidas["brilho"] < L["brilho_min"]:
        problema("escura", "A imagem está escura demais.")
    if medidas["contraste"] < L["contraste_min"]:
        problema("sem_contraste", "A imagem tem pouco contraste: o traçado não se distingue do fundo.")
    if medidas["nitidez"] < L["nitidez_rejeita"]:
        problema("desfocada", "A imagem está desfocada (borrada).")
    elif medidas["nitidez"] < L["nitidez_aviso"]:
        aviso("pouco_nitida", "A imagem está um pouco desfocada. O resultado pode ser menos confiável.")
    if medidas["fracao_tracado"] < L["tracado_min"]:
        problema("sem_tracado", "Não foi encontrado traçado de ECG (linhas escuras) na imagem.")
    elif medidas["fracao_tracado"] > L["tracado_max"]:
        problema("escuro_demais", "Há área escura demais para um ECG impresso. A imagem parece não ser um ECG.")
    if medidas["faixas"] < L["faixas_min"]:
        problema("poucas_faixas",
                 f"Foram encontradas {medidas['faixas']} faixa(s) de traçado; um ECG de 12 derivações "
                 f"tem pelo menos 3. O ECG pode estar incompleto ou não ser de 12 derivações.")
    elif medidas["faixas"] > L["faixas_max"]:
        problema("faixas_demais",
                 f"Foram encontradas {medidas['faixas']} faixas de traçado; um ECG no layout 3×4 tem 4 "
                 f"(3 de derivações + a tira de ritmo).")
    elif medidas["faixas"] < L["faixas_esperadas"]:
        aviso("faixas_abaixo", "Foram encontradas só 3 faixas de traçado (a tira de ritmo pode estar ausente).")

    # Estilo da base (D34): só depois das checagens básicas, para a mensagem ficar clara
    if not problemas:
        motivos = []
        if medidas["brilho"] < L["estilo_brilho_min"]:
            motivos.append("o fundo não é claro como o papel de ECG")
        if medidas["fracao_tracado"] > L["estilo_tracado_max"]:
            motivos.append("há área escura demais para um traçado de ECG")
        if not tem_quadro:
            motivos.append("não foi encontrado o quadro rosa do papel milimetrado")
        if medidas["grade"] < L["grade_razao_min"]:
            motivos.append("não foi encontrada a grade do papel milimetrado")
        if motivos:
            problema("nao_parece_ecg",
                     "A imagem não parece um ECG impresso no estilo aceito pela ferramenta: "
                     + "; ".join(motivos) + ". Envie a folha inteira de um ECG de 12 derivações.")

    if not problemas:
        proporcao = largura / altura
        if not (L["proporcao_min"] <= proporcao <= L["proporcao_max"]):
            aviso("proporcao", "A proporção da imagem é diferente da de uma folha de ECG. Confira se ela está completa.")
        if largura < L["largura_recomendada"]:
            aviso("resolucao", f"Resolução baixa ({largura} px de largura). Recomendado: 1200 px ou mais.")

    if sugestao is not None:
        aviso("bordas", "A imagem parece ter bordas ou fundo além do papel. Há uma sugestão de recorte "
                        "(o modelo foi treinado com a folha inteira, sem fundo).")
    return Qualidade(
        aprovada=not problemas,
        problemas=problemas,
        avisos=avisos,
        medidas=medidas,
        sugestao_recorte=sugestao,
        area_ecg=area_ecg,
    )
