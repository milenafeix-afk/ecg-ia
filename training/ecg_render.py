"""
Gerador de imagens de ECG de 12 derivações a partir de sinais digitais.

Converte um sinal (amostras x 12 derivações, em mV) em uma imagem que imita
um ECG impresso no layout 3x4 padrão, com tira de ritmo de DII.

Escalas físicas do papel de ECG:
  - velocidade: 25 mm/s  -> 1 s ocupa 25 mm na horizontal
  - ganho:      10 mm/mV -> 1 mV ocupa 10 mm na vertical
  - grade: quadrado pequeno = 1 mm (0,04 s; 0,1 mV)
           quadrado grande  = 5 mm (0,2 s;  0,5 mV)

A imagem é desenhada em milímetros e convertida em pixels pelo fator
px_per_mm. Exemplo: com px_per_mm = 4, 1 s vira 100 px e 1 mV vira 40 px.

Regra contra "atalhos" do modelo: nenhuma informação de diagnóstico é
escrita na imagem. Os únicos textos são os nomes das derivações, iguais
em todas as imagens.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Layout 3x4 padrão: cada linha da tabela é uma faixa da página e cada
# coluna mostra uma janela de 2,5 s (coluna k mostra de 2,5k a 2,5(k+1) s).
LAYOUT_3X4 = [
    ["I", "AVR", "V1", "V4"],
    ["II", "AVL", "V2", "V5"],
    ["III", "AVF", "V3", "V6"],
]
RHYTHM_LEAD = "II"
DISPLAY_NAMES = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}


@dataclass
class RenderConfig:
    px_per_mm: float = 4.0
    speed_mm_s: float = 25.0       # velocidade do papel
    gain_mm_mv: float = 10.0       # ganho
    duration_s: float = 10.0       # duração do registro
    margin_mm: float = 10.0        # margem (contém o pulso de calibração)
    row_height_mm: float = 40.0    # altura de cada faixa (cerca de +-2 mV)
    grid_minor_bgr: tuple = (215, 205, 250)  # rosa claro (formato BGR)
    grid_major_bgr: tuple = (150, 130, 235)  # rosa mais escuro
    paper_bgr: tuple = (250, 250, 255)
    trace_bgr: tuple = (20, 20, 20)
    trace_thickness_px: int = 2
    draw_calibration: bool = True
    draw_lead_names: bool = True

    @property
    def width_mm(self) -> float:
        return 2 * self.margin_mm + self.duration_s * self.speed_mm_s

    @property
    def height_mm(self) -> float:
        return 2 * self.margin_mm + 4 * self.row_height_mm  # 3 faixas + ritmo


def _normalize_name(name: str) -> str:
    """'aVR', 'avr' e 'AVR' viram 'AVR'."""
    return name.strip().upper()


def _row_baseline_mm(cfg: RenderConfig, row: int) -> float:
    """Posição vertical (mm) da linha de base da faixa `row` (0 a 3)."""
    return cfg.margin_mm + (row + 0.5) * cfg.row_height_mm


def _draw_grid(img: np.ndarray, cfg: RenderConfig) -> None:
    h, w = img.shape[:2]
    ppm = cfg.px_per_mm
    n_x = int(cfg.width_mm) + 1
    n_y = int(cfg.height_mm) + 1
    # Primeiro as linhas finas (1 mm), depois as grossas (5 mm) por cima.
    for major in (False, True):
        color = cfg.grid_major_bgr if major else cfg.grid_minor_bgr
        for i in range(n_x):
            if (i % 5 == 0) == major:
                x = int(round(i * ppm))
                if x < w:
                    cv2.line(img, (x, 0), (x, h - 1), color, 1)
        for j in range(n_y):
            if (j % 5 == 0) == major:
                y = int(round(j * ppm))
                if y < h:
                    cv2.line(img, (0, y), (w - 1, y), color, 1)


def _polyline(img, xs_mm, ys_mm, cfg: RenderConfig) -> None:
    """Desenha uma curva com precisão subpixel (shift=4 -> 1/16 de pixel)."""
    shift = 4
    scale = cfg.px_per_mm * (1 << shift)
    pts = np.stack([xs_mm * scale, ys_mm * scale], axis=1)
    pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, cfg.trace_bgr,
                  cfg.trace_thickness_px, cv2.LINE_AA, shift)


def _draw_calibration_pulse(img, cfg: RenderConfig, row: int) -> None:
    """Pulso padrão de 1 mV x 0,2 s na margem esquerda."""
    base = _row_baseline_mm(cfg, row)
    x0 = cfg.margin_mm * 0.2
    width = 0.2 * cfg.speed_mm_s          # 0,2 s = 5 mm
    height = 1.0 * cfg.gain_mm_mv         # 1 mV = 10 mm
    xs = np.array([x0, x0 + 1, x0 + 1, x0 + 1 + width, x0 + 1 + width, x0 + 2 + width])
    ys = np.array([base, base, base - height, base - height, base, base])
    _polyline(img, xs, ys, cfg)


def render_ecg(signal_mv: np.ndarray, fs: float, lead_names: list[str],
               cfg: RenderConfig | None = None) -> np.ndarray:
    """
    Gera a imagem (BGR, uint8) de um ECG de 12 derivações.

    signal_mv  : array (n_amostras, 12) em milivolts
    fs         : frequência de amostragem em Hz (ex.: 500)
    lead_names : nomes das colunas de `signal_mv`. A PTB-XL usa a ordem
                 I, II, III, AVL, AVR, AVF, V1..V6, com AVL ANTES de AVR,
                 por isso a busca é feita por nome, nunca por posição.
    """
    cfg = cfg or RenderConfig()
    if signal_mv.ndim != 2 or signal_mv.shape[1] != len(lead_names):
        raise ValueError("signal_mv deve ter formato (n_amostras, n_derivacoes)")
    idx = {_normalize_name(n): i for i, n in enumerate(lead_names)}
    needed = {n for row in LAYOUT_3X4 for n in row} | {RHYTHM_LEAD}
    missing = needed - idx.keys()
    if missing:
        raise ValueError(f"Derivações ausentes: {sorted(missing)}")

    n_samples = int(round(cfg.duration_s * fs))
    sig = np.nan_to_num(signal_mv[:n_samples].astype(np.float64))
    if sig.shape[0] < n_samples:
        raise ValueError("Sinal mais curto que a duração configurada")

    w_px = int(round(cfg.width_mm * cfg.px_per_mm))
    h_px = int(round(cfg.height_mm * cfg.px_per_mm))
    img = np.empty((h_px, w_px, 3), dtype=np.uint8)
    img[:] = cfg.paper_bgr
    _draw_grid(img, cfg)

    t = np.arange(n_samples) / fs                      # tempo em segundos
    col_dur = cfg.duration_s / 4                       # 2,5 s por coluna
    samples_per_col = int(round(col_dur * fs))

    def x_mm(seconds):
        return cfg.margin_mm + seconds * cfg.speed_mm_s

    # Três faixas com quatro derivações cada.
    for row, leads in enumerate(LAYOUT_3X4):
        base = _row_baseline_mm(cfg, row)
        for col, lead in enumerate(leads):
            a, b = col * samples_per_col, (col + 1) * samples_per_col
            v = sig[a:b, idx[lead]]
            _polyline(img, x_mm(t[a:b]), base - v * cfg.gain_mm_mv, cfg)
            if col > 0:  # pequena marca separando as colunas
                xs = np.array([x_mm(t[a])] * 2)
                ys = np.array([base - 3, base + 3])
                _polyline(img, xs, ys, cfg)
            if cfg.draw_lead_names:
                org = (int((x_mm(t[a]) + 1) * cfg.px_per_mm),
                       int((base - cfg.row_height_mm * 0.3) * cfg.px_per_mm))
                cv2.putText(img, DISPLAY_NAMES.get(lead, lead), org,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.12 * cfg.px_per_mm,
                            cfg.trace_bgr, 1, cv2.LINE_AA)
        if cfg.draw_calibration:
            _draw_calibration_pulse(img, cfg, row)

    # Tira de ritmo: DII nos 10 s completos.
    base = _row_baseline_mm(cfg, 3)
    _polyline(img, x_mm(t), base - sig[:, idx[RHYTHM_LEAD]] * cfg.gain_mm_mv, cfg)
    if cfg.draw_lead_names:
        org = (int((x_mm(0) + 1) * cfg.px_per_mm),
               int((base - cfg.row_height_mm * 0.3) * cfg.px_per_mm))
        cv2.putText(img, "II", org, cv2.FONT_HERSHEY_SIMPLEX,
                    0.12 * cfg.px_per_mm, cfg.trace_bgr, 1, cv2.LINE_AA)
    if cfg.draw_calibration:
        _draw_calibration_pulse(img, cfg, 3)
    return img


def lead_boxes_px(cfg: RenderConfig | None = None) -> dict[str, tuple[int, int, int, int]]:
    """
    Retângulos (x0, y0, x1, y1) em pixels de cada derivação no layout.
    Será usado depois para resumir o mapa de ativação por derivação.
    """
    cfg = cfg or RenderConfig()
    ppm = cfg.px_per_mm
    col_w = cfg.duration_s / 4 * cfg.speed_mm_s
    boxes = {}
    for row, leads in enumerate(LAYOUT_3X4):
        y0 = cfg.margin_mm + row * cfg.row_height_mm
        for col, lead in enumerate(leads):
            x0 = cfg.margin_mm + col * col_w
            boxes[lead] = (int(x0 * ppm), int(y0 * ppm),
                           int((x0 + col_w) * ppm), int((y0 + cfg.row_height_mm) * ppm))
    y0 = cfg.margin_mm + 3 * cfg.row_height_mm
    boxes["II_RITMO"] = (int(cfg.margin_mm * ppm), int(y0 * ppm),
                         int((cfg.margin_mm + 4 * col_w) * ppm),
                         int((y0 + cfg.row_height_mm) * ppm))
    return boxes
