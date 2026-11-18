"""
Divide um modelo ONNX grande em arquivos menores (limite de 100 MB por arquivo do GitHub).

Usa o recurso oficial de "dados externos" do formato ONNX: o arquivo .onnx guarda só a
estrutura da rede, e os pesos ficam em arquivos .bin ao lado, cada um com menos de
`--limite-mb`. Os pesos são copiados byte a byte: o modelo dividido dá exatamente as
mesmas respostas. O ONNX Runtime e a biblioteca onnx leem os .bin automaticamente.

Uso:
    .venv\\Scripts\\python training\\dividir_onnx.py ENTRADA.onnx PASTA_SAIDA [--limite-mb 60]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import external_data_helper, numpy_helper


def dividir(entrada: Path, pasta: Path, limite_mb: float = 60.0) -> list[Path]:
    modelo = onnx.load(str(entrada))
    pasta.mkdir(parents=True, exist_ok=True)
    base = entrada.stem
    limite = int(limite_mb * 1024 * 1024)
    parte, ocupado, arquivos = 1, 0, {}

    for tensor in modelo.graph.initializer:
        dados = numpy_helper.to_array(tensor).tobytes()
        if len(dados) < 1024:          # tensores minúsculos ficam dentro do .onnx
            continue
        if ocupado and ocupado + len(dados) > limite:
            parte, ocupado = parte + 1, 0
        nome = f"{base}.pesos{parte}.bin"
        caminho = pasta / nome
        if nome not in arquivos:
            arquivos[nome] = open(caminho, "wb")
        arquivos[nome].write(dados)
        external_data_helper.set_external_data(tensor, location=nome, offset=ocupado, length=len(dados))
        tensor.ClearField("raw_data")
        for campo in ("float_data", "int32_data", "int64_data", "double_data"):
            tensor.ClearField(campo)
        tensor.data_location = onnx.TensorProto.EXTERNAL
        ocupado += len(dados)

    for f in arquivos.values():
        f.close()
    saida = pasta / entrada.name
    onnx.save(modelo, str(saida))
    return [saida] + [pasta / n for n in arquivos]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", type=Path)
    ap.add_argument("pasta_saida", type=Path)
    ap.add_argument("--limite-mb", type=float, default=60.0)
    a = ap.parse_args()
    for p in dividir(a.entrada, a.pasta_saida, a.limite_mb):
        print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")
