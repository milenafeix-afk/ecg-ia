"""Inferência ONNX e CAM, usando o modelo FALSO dos testes (ver conftest.py)."""

import numpy as np
import onnxruntime as ort
from PIL import Image

import imagens_teste as it
from backend.modelo import letterbox, sobrepor_mapa


def test_letterbox_mantem_proporcao():
    img = Image.new("RGB", (1000, 1000), "black")
    saida, caixa = letterbox(img, 768, 512)
    assert saida.size == (768, 512)
    assert caixa == (128, 0, 640, 512)                     # quadrado centralizado
    assert saida.getpixel((10, 10)) == (255, 255, 255)     # borda branca
    assert saida.getpixel((384, 256)) == (0, 0, 0)


def test_previsao_soma_um_e_cam_no_tamanho_da_imagem(modelo_falso):
    img = it.ecg_sintetico()
    p = modelo_falso.prever(img)
    assert abs(p.probabilidades.sum() - 1) < 1e-6
    assert p.classe in modelo_falso.classes
    assert p.cam.shape == (img.height, img.width)
    assert 0 <= p.cam.min() and p.cam.max() <= 1 + 1e-6


def test_cam_igual_a_definicao(modelo_falso, pasta_modelo_falso):
    """Conferência do CAM: a média do mapa M_c (sem ReLU) + viés deve dar o logit da classe c."""
    img = it.ecg_sintetico()
    x, _ = modelo_falso.preprocessar(img)
    sessao = ort.InferenceSession(str(pasta_modelo_falso / "modelo_ecg.onnx"), providers=["CPUExecutionProvider"])
    logits, mapa = sessao.run(["logits", "mapa"], {"imagem": x})
    for c in range(4):
        m_c = np.tensordot(modelo_falso.pesos[c], mapa[0], axes=1)
        assert abs(m_c.mean() - logits[0, c]) < 1e-4       # o viés do modelo falso é zero


def test_mapa_rgba(modelo_falso):
    img = it.ecg_sintetico()
    p = modelo_falso.prever(img)
    reduzida, mapa = sobrepor_mapa(img, p.cam, largura_max=800)
    assert reduzida.width == 800 and mapa.size == reduzida.size and mapa.mode == "RGBA"


def test_modelo_dividido_da_o_mesmo_resultado(modelo_falso, pasta_modelo_falso, tmp_path):
    """O modelo do site tem os pesos em arquivos .bin separados (D37): o resultado tem de ser idêntico."""
    import shutil
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
    from dividir_onnx import dividir
    from backend.modelo import ModeloECG

    arquivos = dividir(pasta_modelo_falso / "modelo_ecg.onnx", tmp_path, limite_mb=0.05)
    assert len(arquivos) >= 2 and arquivos[1].suffix == ".bin"   # estrutura + arquivo(s) de pesos
    shutil.copy(pasta_modelo_falso / "modelo_ecg.json", tmp_path)
    dividido = ModeloECG(tmp_path / "modelo_ecg.onnx", tmp_path / "modelo_ecg.json")
    img = it.ecg_sintetico()
    a, b = modelo_falso.prever(img), dividido.prever(img)
    assert np.array_equal(a.probabilidades, b.probabilidades) and np.array_equal(a.cam, b.cam)


def test_determinismo(modelo_falso):
    img = it.ecg_sintetico()
    assert np.array_equal(modelo_falso.prever(img).probabilidades, modelo_falso.prever(img).probabilidades)
