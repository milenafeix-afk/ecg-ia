"""
Gera training/notebooks/03_calibrar_qualidade.ipynb.

O caderno roda no Colab e usa CÓPIAS EXATAS de backend/qualidade.py e
backend/modelo.py (coladas aqui na hora de gerar), para testar no Colab o
mesmo código que roda no site. Se esses arquivos mudarem, gere de novo:

    .venv\\Scripts\\python training\\gerar_notebook_03.py
"""

from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "training" / "notebooks" / "03_calibrar_qualidade.ipynb"


def ler(caminho: str) -> str:
    return (RAIZ / caminho).read_text(encoding="utf-8")


CONFIG_COLAB = '''"""Versão mínima de backend/config.py para o Colab (só os limites usados pela qualidade)."""
MAX_BYTES = 10 * 1024 * 1024
MIN_LARGURA, MIN_ALTURA = 600, 400
MAX_PIXELS = 30_000_000
FORMATOS_ACEITOS = {"PNG", "JPEG"}
'''

MD_INICIO = """# 03 — Calibrar o controle de qualidade com as imagens reais

**Objetivo:** conferir, nas 491 imagens únicas da base, o mesmo código de controle de qualidade e de inferência que roda no site.

O caderno responde a quatro perguntas:
1. O controle de qualidade **aceita** as imagens reais da base? (Se recusar alguma, é um erro dos limites, porque elas são exatamente o tipo de imagem que o site deve aceitar.)
2. Ele **recusa** versões estragadas dessas imagens (borradas, escuras, em pé, cortadas)?
3. O site prevê **o mesmo** que o treino? Conferido na **validação** (o teste não é usado de novo).
4. Como é o layout das imagens (D8) e se há textos com dados do paciente.

Também salva no Drive **8 imagens de exemplo** (2 por classe, da parte de teste) para a demonstração ao vivo.

**Como rodar:** igual ao notebook 02. *Ambiente de execução → Executar tudo*. **Não precisa de GPU.**

No fim, copie o texto da última célula e cole no chat.

Este caderno é gerado por `training/gerar_notebook_03.py`, que copia o código do site. Não edite as células `%%writefile` à mão."""

PREPARO = '''# 1. Google Drive, base de dados e bibliotecas
!pip -q install onnx onnxruntime

import os, io, json, time, shutil, zipfile, sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

from google.colab import drive
drive.mount("/content/drive")

ZIP_DRIVE = Path("/content/drive/MyDrive/Zip IA/archive.zip")
DADOS = Path("/content/ECG_DATA")
TREINO = Path("/content/drive/MyDrive/ecg-ia/treino_02")
DEMO = Path("/content/drive/MyDrive/ecg-ia/amostras_demo")
assert (TREINO / "divisao.csv").exists(), "Não achei treino_02/divisao.csv no Drive. Esta é a conta certa?"
assert (TREINO / "modelo_ecg.onnx").exists(), "Não achei o modelo no Drive."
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
print(divisao.parte.value_counts().to_dict(), "| total:", len(divisao))'''

IMPORTAR = '''# 3. Importar o código do site
sys.path.insert(0, "/content")
import importlib, backend.qualidade, backend.modelo
importlib.reload(backend.qualidade); importlib.reload(backend.modelo)
from backend.qualidade import carregar_imagem, aplicar_ajustes, avaliar_qualidade, ErroImagem, LIMITES
from backend.modelo import ModeloECG
print("Limites em uso:", LIMITES)'''

QUALIDADE_REAL = '''# 4. Pergunta 1: o controle de qualidade aceita as imagens reais?
linhas = []
t0 = time.time()
for _, r in divisao.iterrows():
    conteudo = (DADOS / r.arquivo).read_bytes()
    try:
        q = avaliar_qualidade(carregar_imagem(conteudo))
        linhas.append({"arquivo": r.arquivo, "classe": r.classe, "parte": r.parte, "bytes": len(conteudo),
                       "aprovada": q.aprovada, "problemas": ",".join(p["codigo"] for p in q.problemas),
                       "avisos": ",".join(a["codigo"] for a in q.avisos),
                       "recorte_sugerido": q.sugestao_recorte is not None, **q.medidas})
    except ErroImagem as e:
        linhas.append({"arquivo": r.arquivo, "classe": r.classe, "parte": r.parte, "bytes": len(conteudo),
                       "aprovada": False, "problemas": "arquivo:" + e.codigo, "avisos": ""})
q_real = pd.DataFrame(linhas)
print(f"{len(q_real)} imagens em {time.time() - t0:.0f} s")
print("Aprovadas:", int(q_real.aprovada.sum()), "de", len(q_real))
print("\\nAprovadas por classe:\\n", q_real.groupby("classe").aprovada.agg(["sum", "count"]))
print("\\nProblemas (recusas):", Counter(c for s in q_real.problemas for c in s.split(",") if c))
print("Avisos:", Counter(c for s in q_real.avisos for c in s.split(",") if c))
medidas = ["brilho", "contraste", "nitidez", "fracao_tracado", "faixas", "grade"]
print("\\nDistribuição das medidas (mínimo, percentis 1/5/50/95 e máximo):")
print(q_real[medidas].describe(percentiles=[.01, .05, .5, .95]).T[["min", "1%", "5%", "50%", "95%", "max"]].round(3))

recusadas = q_real[~q_real.aprovada]
if len(recusadas):
    print("\\nExemplos de recusadas:")
    print(recusadas[["arquivo", "classe", "problemas"]].head(10).to_string())
    fig, axes = plt.subplots(1, min(3, len(recusadas)), figsize=(18, 4.5), squeeze=False)
    for ax, (_, r) in zip(axes[0], recusadas.head(3).iterrows()):
        with Image.open(DADOS / r.arquivo) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{r.classe}: {r.problemas}", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.show()'''

QUALIDADE_ESTRAGADA = '''# 5. Pergunta 2: ele recusa versões estragadas das imagens? (40 imagens da validação)
import cv2
rng = np.random.default_rng(0)
amostra = divisao[divisao.parte == "validacao"].sample(40, random_state=0)

def borrada(im):   return Image.fromarray(cv2.GaussianBlur(np.asarray(im), (0, 0), 6))
def escura(im):    return Image.fromarray((np.asarray(im) * 0.15).astype(np.uint8))
def em_pe(im):     return im.rotate(90, expand=True)
def metade(im):    return im.crop((0, 0, im.width, im.height // 3))   # só o terço de cima
def ruido(im):     return Image.fromarray(rng.integers(0, 256, (im.height, im.width, 3), dtype=np.uint8))
def em_branco(im): return Image.new("RGB", im.size, "white")

def avaliar_img(im):
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=90)
    try:
        return avaliar_qualidade(carregar_imagem(buf.getvalue()))
    except ErroImagem as e:
        return e

estragos = {"borrada": borrada, "escura": escura, "em pé": em_pe, "só o terço de cima": metade,
            "ruído": ruido, "em branco": em_branco}
res_estragos = {}
for nome, f in estragos.items():
    recusas, codigos = 0, Counter()
    for _, r in amostra.iterrows():
        with Image.open(DADOS / r.arquivo) as im:
            q = avaliar_img(f(im.convert("RGB")))
        if isinstance(q, ErroImagem):
            recusas += 1; codigos["arquivo:" + q.codigo] += 1
        elif not q.aprovada:
            recusas += 1; codigos.update(p["codigo"] for p in q.problemas)
    res_estragos[nome] = {"recusadas": recusas, "de": len(amostra), "motivos": dict(codigos)}
    print(f"{nome:20s} recusadas {recusas:2d} de {len(amostra)} | {dict(codigos)}")'''

PARIDADE = '''# 6. Pergunta 3: o código do site prevê o mesmo que o treino? (só VALIDAÇÃO; o teste não é usado de novo)
from sklearn.metrics import f1_score, accuracy_score
modelo = ModeloECG(TREINO / "modelo_ecg.onnx", TREINO / "modelo_ecg.json")
val = divisao[divisao.parte == "validacao"]
ys, ps, tempos = [], [], []
for _, r in val.iterrows():
    with Image.open(DADOS / r.arquivo) as im:
        img = im.convert("RGB")
    t0 = time.time()
    p = modelo.prever(img)
    tempos.append(time.time() - t0)
    ys.append(modelo.classes.index(r.classe)); ps.append(p.indice)
f1_site = float(f1_score(ys, ps, average="macro"))
meta_treino = json.loads((TREINO / "resultado_teste.json").read_text())
print(f"F1 macro na validação pelo código do site: {f1_site:.4f}")
print(f"F1 macro na validação registrado no treino: {meta_treino['f1_macro_validacao']:.4f}")
print(f"Acurácia na validação: {accuracy_score(ys, ps):.4f} | tempo médio por imagem: {np.mean(tempos):.2f} s")
# O treino usou meia precisão na GPU (autocast); por isso uma diferença de UMA imagem pode acontecer.
print("IGUAIS" if abs(f1_site - meta_treino["f1_macro_validacao"]) < 0.002 else "DIFERENTES: avise no chat")'''

VISUAL = '''# 7. Pergunta 4: layout (D8) e textos nas imagens. Uma imagem de cada classe, grande
fig, axes = plt.subplots(4, 1, figsize=(16, 46))
for ax, c in zip(axes, ["infarto", "batimento_anormal", "historico_infarto", "normal"]):
    a = divisao[(divisao.parte == "treino") & (divisao.classe == c)].arquivo.iloc[0]
    with Image.open(DADOS / a) as im:
        ax.imshow(im.convert("RGB"))
    ax.set_title(c, fontsize=14); ax.axis("off")
plt.tight_layout(); plt.show()
print("Tire um print de UMA destas imagens e cole no chat (para conferir o layout e se há texto com dados).")'''

DEMO_CELL = '''# 8. Salvar 8 imagens de exemplo para a demonstração (2 por classe, da parte de TESTE)
DEMO.mkdir(parents=True, exist_ok=True)
salvas = []
for c in ["infarto", "batimento_anormal", "historico_infarto", "normal"]:
    for i, a in enumerate(divisao[(divisao.parte == "teste") & (divisao.classe == c)].arquivo.iloc[:2]):
        destino = DEMO / f"{c}_{i + 1}{Path(a).suffix.lower()}"
        shutil.copy(DADOS / a, destino)
        salvas.append(destino.name)
print("Salvas em MyDrive/ecg-ia/amostras_demo:", salvas)'''

RESUMO = '''# 9. Resumo para colar no chat
resumo = {
    "aprovadas": int(q_real.aprovada.sum()), "total": len(q_real),
    "aprovadas_por_classe": {c: [int(g.aprovada.sum()), len(g)] for c, g in q_real.groupby("classe")},
    "problemas": dict(Counter(c for s in q_real.problemas for c in s.split(",") if c)),
    "avisos": dict(Counter(c for s in q_real.avisos for c in s.split(",") if c)),
    "recusadas_exemplos": q_real[~q_real.aprovada][["arquivo", "problemas"]].head(8).values.tolist(),
    "medidas": {m: {k: round(float(v), 4) for k, v in q_real[m].describe(percentiles=[.01, .05, .5]).items()
                    if k in ("min", "1%", "5%", "50%", "max")} for m in medidas if m in q_real},
    "tamanhos": Counter(f"{w}x{h}" for w, h in zip(q_real.get("largura", []), q_real.get("altura", []))).most_common(3),
    "bytes_max": int(q_real.bytes.max()),
    "estragadas": res_estragos,
    "f1_validacao_site": round(f1_site, 4), "f1_validacao_treino": meta_treino["f1_macro_validacao"],
    "segundos_por_imagem_colab": round(float(np.mean(tempos)), 3),
    "amostras_demo": salvas,
}
print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str))'''


def celula_codigo(fonte: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": fonte.splitlines(keepends=True)}


def celula_texto(fonte: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": fonte.splitlines(keepends=True)}


def main() -> None:
    escrever = "# 2. Copiar o código do site (gerado automaticamente; não edite)\n" \
               "import os\nos.makedirs('/content/backend', exist_ok=True)\n" \
               "open('/content/backend/__init__.py', 'w').close()\n"
    celulas = [
        celula_texto(MD_INICIO),
        celula_codigo(PREPARO),
        celula_codigo(escrever),
        celula_codigo("%%writefile /content/backend/config.py\n" + CONFIG_COLAB),
        celula_codigo("%%writefile /content/backend/qualidade.py\n" + ler("backend/qualidade.py")),
        celula_codigo("%%writefile /content/backend/modelo.py\n" + ler("backend/modelo.py")),
        celula_codigo(IMPORTAR),
        celula_codigo(QUALIDADE_REAL),
        celula_codigo(QUALIDADE_ESTRAGADA),
        celula_codigo(PARIDADE),
        celula_codigo(VISUAL),
        celula_codigo(DEMO_CELL),
        celula_codigo(RESUMO),
    ]
    nb = {"cells": celulas, "metadata": {"colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    SAIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gerado:", SAIDA)


if __name__ == "__main__":
    main()
