"""
Testes do gerador de imagens. Verificam se as escalas físicas estão certas:
  - 1 mV deve virar 10 mm (ganho)
  - 1 s deve virar 25 mm (velocidade)
  - cada derivação deve ser desenhada no lugar certo, procurada pelo nome

Rodar com: pytest tests/   (ou: python tests/test_ecg_render.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from ecg_render import RenderConfig, render_ecg, lead_boxes_px, _row_baseline_mm  # noqa: E402
from photo_augment import photo_like  # noqa: E402

FS = 500
N = 10 * FS
PTBXL_ORDER = ["I", "II", "III", "AVL", "AVR", "AVF",
               "V1", "V2", "V3", "V4", "V5", "V6"]
TOL_PX = 3  # tolerância de 3 px (menos de 1 mm com 4 px/mm)

# Padrão físico do papel de ECG. Ficam escritos aqui de propósito: se o
# teste usasse os valores da própria configuração, um erro na configuração
# passaria despercebido (o esperado mudaria junto com o medido).
GANHO_PADRAO_MM_MV = 10.0
VELOCIDADE_PADRAO_MM_S = 25.0


def _dark_rows(img, x):
    """Linhas (y) com pixel escuro (traçado) na coluna x."""
    col = img[:, x, :].astype(int)
    return np.where(col.max(axis=1) < 110)[0]


def test_tamanho_da_imagem():
    cfg = RenderConfig()
    img = render_ecg(np.zeros((N, 12)), FS, PTBXL_ORDER, cfg)
    assert img.shape == (round(cfg.height_mm * cfg.px_per_mm),
                         round(cfg.width_mm * cfg.px_per_mm), 3)


def test_ganho_1mv_vira_10mm():
    cfg = RenderConfig()
    sig = np.zeros((N, 12))
    sig[:, PTBXL_ORDER.index("I")] = 1.0          # 1 mV constante em DI
    img = render_ecg(sig, FS, PTBXL_ORDER, cfg)
    x = int((cfg.margin_mm + 1.25 * VELOCIDADE_PADRAO_MM_S) * cfg.px_per_mm)  # meio da coluna
    base_px = _row_baseline_mm(cfg, 0) * cfg.px_per_mm
    ys = _dark_rows(img, x)
    ys = ys[ys < base_px + 5]                       # só a faixa de DI
    medido = base_px - ys.mean()
    esperado = 1.0 * GANHO_PADRAO_MM_MV * cfg.px_per_mm  # 40 px
    assert abs(medido - esperado) <= TOL_PX, (medido, esperado)


def test_velocidade_1s_vira_25mm():
    cfg = RenderConfig()
    sig = np.zeros((N, 12))
    k = int(4.0 * FS)                               # pico em t = 4,0 s
    sig[k - 5:k + 6, PTBXL_ORDER.index("II")] = np.interp(
        np.arange(11), [0, 5, 10], [0, 2.0, 0])
    img = render_ecg(sig, FS, PTBXL_ORDER, cfg)
    boxes = lead_boxes_px(cfg)
    x0, y0, x1, y1 = boxes["II_RITMO"]
    faixa = img[y0:y1, x0 + 40:x1].astype(int).max(axis=2) < 110
    ys, xs = np.nonzero(faixa)
    x_pico = xs[ys.argmin()] + x0 + 40              # ponto mais alto do traçado
    esperado = (cfg.margin_mm + 4.0 * VELOCIDADE_PADRAO_MM_S) * cfg.px_per_mm  # 440 px
    assert abs(x_pico - esperado) <= TOL_PX, (x_pico, esperado)


def test_derivacoes_procuradas_pelo_nome():
    """Na PTB-XL, AVL vem antes de AVR. O gerador não pode trocá-las."""
    cfg = RenderConfig()
    sig = np.zeros((N, 12))
    sig[:, PTBXL_ORDER.index("AVR")] = 1.0          # aVR para cima
    sig[:, PTBXL_ORDER.index("AVL")] = -1.0         # aVL para baixo
    img = render_ecg(sig, FS, PTBXL_ORDER, cfg)
    x = int((cfg.margin_mm + 3.75 * cfg.speed_mm_s) * cfg.px_per_mm)  # meio da coluna 2
    for row, sinal in ((0, +1), (1, -1)):           # linha 0 = aVR, linha 1 = aVL
        base = _row_baseline_mm(cfg, row) * cfg.px_per_mm
        lim = cfg.row_height_mm / 2 * cfg.px_per_mm
        ys = _dark_rows(img, x)
        ys = ys[np.abs(ys - base) < lim]
        assert np.sign(base - ys.mean()) == sinal


def test_renderizacao_deterministica():
    sig = np.random.default_rng(0).normal(0, 0.3, size=(N, 12))
    a = render_ecg(sig, FS, PTBXL_ORDER)
    b = render_ecg(sig, FS, PTBXL_ORDER)
    assert np.array_equal(a, b)


def test_degradacao_reprodutivel_e_mesmo_formato():
    img = render_ecg(np.zeros((N, 12)), FS, PTBXL_ORDER)
    a = photo_like(img, np.random.default_rng(7))
    b = photo_like(img, np.random.default_rng(7))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_perspectiva_mantem_a_pagina_inteira_no_quadro():
    """
    A perspectiva preserva retas: se os 4 cantos da página continuam dentro
    da imagem, a página inteira continua. Verificado em 200 sorteios.
    (Uma versão anterior deslocava cantos para fora e cortava DI-DIII.)
    """
    import cv2
    from photo_augment import perspective
    img = render_ecg(np.zeros((N, 12)), FS, PTBXL_ORDER)
    h, w = img.shape[:2]
    cantos = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    for seed in range(200):
        _, m = perspective(img, np.random.default_rng(seed), return_matrix=True)
        novos = cv2.perspectiveTransform(cantos, m).reshape(-1, 2)
        assert (novos[:, 0] >= -0.5).all() and (novos[:, 0] <= w + 0.5).all(), f"semente {seed}"
        assert (novos[:, 1] >= -0.5).all() and (novos[:, 1] <= h + 0.5).all(), f"semente {seed}"

if __name__ == "__main__":
    falhas = 0
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            try:
                fn()
                print(f"OK    {nome}")
            except AssertionError as e:
                falhas += 1
                print(f"FALHA {nome}: {e}")
    sys.exit(1 if falhas else 0)
