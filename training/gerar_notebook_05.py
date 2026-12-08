"""
Gera training/notebooks/05_exportar_imagens_teste.ipynb.

O caderno roda no Colab (sem GPU) e separa, do archive.zip, só as 74 imagens
da parte de TESTE (divisão de treino_02/divisao.csv), organizadas por classe,
num zip pequeno salvo no Drive para testar o site no computador local.

    .venv\\Scripts\\python training\\gerar_notebook_05.py
"""

from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "training" / "notebooks" / "05_exportar_imagens_teste.ipynb"

MD_INICIO = """# 05 — Exportar as imagens de TESTE para usar no site

**Objetivo:** separar do `archive.zip` só as **74 imagens da parte de teste** (as que o modelo nunca usou), organizadas por classe, num zip pequeno no Drive: `MyDrive/ecg-ia/imagens_teste_site.zip`.

Por que só o teste: as imagens de treino o modelo já viu, e as de validação foram usadas para escolher o modelo (D35). Só o teste mostra o desempenho de forma honesta.

**Como rodar:** *Ambiente de execução → Executar tudo*. **Não precisa de GPU.** No fim, baixe o zip do Drive e avise no chat.

Este caderno é gerado por `training/gerar_notebook_05.py`."""

PREPARO = '''# 1. Google Drive e base de dados
import zipfile, hashlib, shutil
from pathlib import Path
import pandas as pd

from google.colab import drive
drive.mount("/content/drive")

ZIP_DRIVE = Path("/content/drive/MyDrive/Zip IA/archive.zip")
DADOS = Path("/content/ECG_DATA")
TREINO = Path("/content/drive/MyDrive/ecg-ia/treino_02")
assert (TREINO / "divisao.csv").exists(), "Não achei treino_02/divisao.csv no Drive. Esta é a conta certa?"
if not DADOS.exists():
    with zipfile.ZipFile(ZIP_DRIVE) as z:
        z.extractall(DADOS)
# O zip guarda as imagens dentro de uma pasta ECG_DATA: desce até a pasta que tem train/ e test/
while not (DADOS / "train").exists():
    subpastas = [p for p in DADOS.iterdir() if p.is_dir()]
    assert len(subpastas) == 1, f"Não achei as pastas train/ e test/ dentro de {DADOS}"
    DADOS = subpastas[0]
print("Imagens em:", DADOS)

divisao = pd.read_csv(TREINO / "divisao.csv")
teste = divisao[divisao.parte == "teste"].sort_values(["classe", "arquivo"]).reset_index(drop=True)
print("Imagens de teste por classe:", teste.classe.value_counts().to_dict(), "| total:", len(teste))
assert len(teste) == 74, "Esperava 74 imagens de teste (D30). Avise no chat."'''

EXPORTAR = '''# 2. Copiar as imagens de teste por classe, conferir o MD5 e montar o zip
PASTA = Path("/content/imagens_teste_site")
shutil.rmtree(PASTA, ignore_errors=True)
linhas = []
for classe, grupo in teste.groupby("classe"):
    (PASTA / "teste" / classe).mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(grupo.itertuples(), start=1):
        origem = DADOS / r.arquivo
        md5 = hashlib.md5(origem.read_bytes()).hexdigest()
        assert md5 == r.md5, f"MD5 diferente do divisao.csv: {r.arquivo}"
        nome = f"teste_{classe}_{i:02d}{origem.suffix.lower()}"
        shutil.copy(origem, PASTA / "teste" / classe / nome)
        linhas.append({"arquivo_local": f"teste/{classe}/{nome}", "classe_verdadeira": classe,
                       "arquivo_original": r.arquivo, "md5": md5})
gabarito = pd.DataFrame(linhas)
gabarito.to_csv(PASTA / "gabarito.csv", index=False)

DESTINO = Path("/content/drive/MyDrive/ecg-ia/imagens_teste_site.zip")
arquivo_zip = shutil.make_archive("/content/imagens_teste_site", "zip", PASTA)
shutil.copy(arquivo_zip, DESTINO)
print(gabarito.classe_verdadeira.value_counts().to_dict())
print(f"Salvo: MyDrive/ecg-ia/imagens_teste_site.zip ({DESTINO.stat().st_size / 1e6:.1f} MB)")
print("MD5 do zip:", hashlib.md5(DESTINO.read_bytes()).hexdigest())'''


def celula_codigo(fonte: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": fonte.splitlines(keepends=True)}


def celula_texto(fonte: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": fonte.splitlines(keepends=True)}


def main() -> None:
    celulas = [celula_texto(MD_INICIO), celula_codigo(PREPARO), celula_codigo(EXPORTAR)]
    nb = {"cells": celulas, "metadata": {"colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    SAIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gerado:", SAIDA)


if __name__ == "__main__":
    main()
