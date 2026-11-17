"""
Preparação comum dos testes.

MODELO FALSO, SÓ PARA TESTES: os testes da API não podem depender do modelo
treinado (que fica no Google Drive). Por isso criamos aqui, em uma pasta
temporária, um ONNX minúsculo com a MESMA interface do modelo real
(entrada "imagem" 1×3×512×768; saídas "logits" com 4 classes e "mapa").
Os pesos são aleatórios: ele não sabe nada de ECG, serve só para testar o
caminho dos dados. Nunca é usado pela aplicação de verdade.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CLASSES = ["infarto", "batimento_anormal", "historico_infarto", "normal"]


def criar_onnx_falso(pasta: Path, canais: int = 8, semente: int = 0) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(semente)
    w_conv = rng.normal(0, 0.05, (canais, 3, 32, 32)).astype(np.float32)
    w_fc = rng.normal(0, 1.0, (len(CLASSES), canais)).astype(np.float32)
    b_fc = np.zeros(len(CLASSES), np.float32)
    nos = [
        helper.make_node("Conv", ["imagem", "w_conv"], ["c"], strides=[32, 32]),
        helper.make_node("Relu", ["c"], ["mapa"]),
        helper.make_node("GlobalAveragePool", ["mapa"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "w_fc", "b_fc"], ["logits"], transB=1),
    ]
    grafo = helper.make_graph(
        nos, "modelo_falso_para_testes",
        [helper.make_tensor_value_info("imagem", TensorProto.FLOAT, ["lote", 3, 512, 768])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["lote", len(CLASSES)]),
         helper.make_tensor_value_info("mapa", TensorProto.FLOAT, ["lote", canais, 16, 24])],
        [numpy_helper.from_array(w_conv, "w_conv"), numpy_helper.from_array(w_fc, "w_fc"),
         numpy_helper.from_array(b_fc, "b_fc")],
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 8
    onnx.checker.check_model(modelo)
    onnx.save(modelo, str(pasta / "modelo_ecg.onnx"))
    meta = {
        "modelo": "MODELO FALSO PARA TESTES (pesos aleatórios)",
        "classes": CLASSES,
        "nomes": {c: c for c in CLASSES},
        "entrada": {"nome": "imagem", "largura": 768, "altura": 512,
                    "media": [0.485, 0.456, 0.406], "desvio": [0.229, 0.224, 0.225]},
    }
    (pasta / "modelo_ecg.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture(scope="session")
def pasta_modelo_falso(tmp_path_factory) -> Path:
    pasta = tmp_path_factory.mktemp("modelo_falso")
    criar_onnx_falso(pasta)
    return pasta


@pytest.fixture(scope="session")
def modelo_falso(pasta_modelo_falso):
    from backend.modelo import ModeloECG
    return ModeloECG(pasta_modelo_falso / "modelo_ecg.onnx", pasta_modelo_falso / "modelo_ecg.json")


@pytest.fixture()
def cliente(pasta_modelo_falso, monkeypatch):
    """Cliente HTTP da API usando o modelo falso."""
    from fastapi.testclient import TestClient
    from backend import app as modulo_app, config

    monkeypatch.setattr(config, "ARQ_ONNX", pasta_modelo_falso / "modelo_ecg.onnx")
    monkeypatch.setattr(config, "ARQ_META", pasta_modelo_falso / "modelo_ecg.json")
    monkeypatch.setattr(config, "ARQ_RESULTADO_TESTE", pasta_modelo_falso / "nao_existe.json")
    modulo_app.limite_analise.acessos.clear()
    modulo_app.limite_chat.acessos.clear()
    with TestClient(modulo_app.app) as c:
        yield c


@pytest.fixture()
def cliente_sem_modelo(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import app as modulo_app, config

    monkeypatch.setattr(config, "ARQ_ONNX", tmp_path / "modelo_ecg.onnx")
    monkeypatch.setattr(config, "ARQ_META", tmp_path / "modelo_ecg.json")
    modulo_app.limite_analise.acessos.clear()
    with TestClient(modulo_app.app) as c:
        yield c
