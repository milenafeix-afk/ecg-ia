"""
Gera training/notebooks/04_comparar_convnext.ipynb (decisão D35).

O caderno roda no Colab: treina duas ConvNeXt-Tiny com a MESMA divisão, entrada e
receita do notebook 02 e compara com a ResNet18 já treinada. A célula final de
conferência usa uma cópia exata de backend/modelo.py (colada aqui na hora de gerar).

    .venv\\Scripts\\python training\\gerar_notebook_04.py
"""

from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "training" / "notebooks" / "04_comparar_convnext.ipynb"

MD = """# 04 — Comparar a ResNet18 com a ConvNeXt pré-treinada em ECG (D35)

**Pedido do professor:** testar a ConvNeXt do Hugging Face que já foi pré-treinada com imagens de ECG.

**O que o caderno faz**
1. Treina **duas** ConvNeXt-Tiny, com a mesma divisão, a mesma entrada (768 × 512) e o mesmo aumento de dados da ResNet18 (notebook 02):
   - `convnext_ecg`: começa da rede pré-treinada com imagens de ECG (`fmenegui/pretrained_image_ecg_doc`, CC BY 4.0, Dias et al., CinC 2024);
   - `convnext_imagenet`: **controle**, começa da mesma arquitetura pré-treinada só com fotos comuns (ImageNet-22k).
2. Compara as três na **validação** e aplica a regra de escolha definida **antes** de ver os resultados: troca a ResNet18 só se uma ConvNeXt tiver F1 macro na validação ≥ 0,9161 + 0,02.
3. Avalia cada ConvNeXt **uma única vez** no teste e compara com a ResNet18 imagem a imagem (teste de McNemar).
4. Exporta as duas para ONNX, no formato que o site já usa, e confere se o código do site lê o arquivo corretamente.

**Como rodar:** *Ambiente de execução → Alterar o tipo de ambiente → GPU (T4)*. Depois, *Executar tudo*. Pode levar uns 30 a 60 minutos. Se desconectar, rode tudo de novo: o treino continua do ponto em que parou.

No fim, copie o texto da última célula e cole no chat.

Este caderno é gerado por `training/gerar_notebook_04.py`. Não edite à mão."""

C1 = r'''# 1. Ambiente, Google Drive, base e divisão (a mesma do notebook 02)
!pip -q install timm onnx onnxruntime

import os, io, sys, json, time, random, hashlib, zipfile, inspect
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import timm
from PIL import Image
import matplotlib.pyplot as plt

SEMENTE = 42
def semear(s=SEMENTE):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
semear()
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "NENHUMA (vai ficar muito lento)")

from google.colab import drive
drive.mount("/content/drive")

ZIP_DRIVE = Path("/content/drive/MyDrive/Zip IA/archive.zip")
DADOS = Path("/content/ECG_DATA")
TREINO_02 = Path("/content/drive/MyDrive/ecg-ia/treino_02")
SAIDA = Path("/content/drive/MyDrive/ecg-ia/treino_04")
SAIDA.mkdir(parents=True, exist_ok=True)
assert (TREINO_02 / "divisao.csv").exists(), "Não achei treino_02/divisao.csv. Esta é a conta certa?"
if not DADOS.exists():
    with zipfile.ZipFile(ZIP_DRIVE) as z:
        z.extractall(DADOS)
while not (DADOS / "train").exists():   # o zip tem uma pasta ECG_DATA dentro
    sub = [p for p in DADOS.iterdir() if p.is_dir()]
    assert len(sub) == 1, f"Não achei train/ e test/ dentro de {DADOS}"
    DADOS = sub[0]

CLASSES = ["infarto", "batimento_anormal", "historico_infarto", "normal"]
IDX = {c: i for i, c in enumerate(CLASSES)}
PARTES = ["treino", "validacao", "teste"]
divisao = pd.read_csv(TREINO_02 / "divisao.csv")
tab = {p: divisao[divisao.parte == p].reset_index(drop=True) for p in PARTES}
RESNET = json.loads((TREINO_02 / "resultado_teste.json").read_text())
print({p: len(t) for p, t in tab.items()}, "| F1 val. da ResNet18:", RESNET["f1_macro_validacao"])
print("timm", timm.__version__, "| torch", torch.__version__)'''

C2 = r'''# 2. Dados: o mesmo pré-processamento e o mesmo aumento de dados do notebook 02
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

LARGURA, ALTURA = 768, 512
MEDIA, DESVIO = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def letterbox(im, largura=LARGURA, altura=ALTURA):
    im = im.convert("RGB")
    escala = min(largura / im.width, altura / im.height)
    novo = (max(1, round(im.width * escala)), max(1, round(im.height * escala)))
    im = im.resize(novo, Image.BILINEAR)
    fundo = Image.new("RGB", (largura, altura), (255, 255, 255))
    fundo.paste(im, ((largura - novo[0]) // 2, (altura - novo[1]) // 2))
    return fundo

final = [transforms.ToTensor(), transforms.Normalize(MEDIA, DESVIO)]
tf_treino = transforms.Compose([
    transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=(255, 255, 255)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2), *final])
tf_avaliacao = transforms.Compose(final)

class ECGDataset(Dataset):
    def __init__(self, tabela, transform):
        self.imagens = []
        for a in tabela.arquivo:
            with Image.open(DADOS / a) as im:
                self.imagens.append(letterbox(im))
        self.rotulos = [IDX[c] for c in tabela.classe]
        self.transform = transform
    def __len__(self): return len(self.rotulos)
    def __getitem__(self, i): return self.transform(self.imagens[i]), self.rotulos[i]

ds = {"treino": ECGDataset(tab["treino"], tf_treino),
      "validacao": ECGDataset(tab["validacao"], tf_avaliacao),
      "teste": ECGDataset(tab["teste"], tf_avaliacao)}
LOTE = 8   # ConvNeXt usa mais memória da GPU que a ResNet18 (que usou 16)
def semear_worker(w): np.random.seed(SEMENTE + w); random.seed(SEMENTE + w)
def carregador(parte, embaralhar=False):
    return DataLoader(ds[parte], batch_size=LOTE, shuffle=embaralhar, num_workers=2,
                      worker_init_fn=semear_worker, generator=torch.Generator().manual_seed(SEMENTE))
n_treino = np.array([(tab["treino"].classe == c).sum() for c in CLASSES], dtype=np.float32)
PESOS = len(tab["treino"]) / (len(CLASSES) * n_treino)
print("Peso por classe:", dict(zip(CLASSES, PESOS.round(2))))'''

C3 = r'''# 3. Os dois pontos de partida da ConvNeXt-Tiny
from huggingface_hub import hf_hub_download

def convnext_ecg():
    """ConvNeXt-Tiny pré-treinada com imagens de ECG (fmenegui/pretrained_image_ecg_doc), cabeça nova de 4 classes."""
    caminho = hf_hub_download("fmenegui/pretrained_image_ecg_doc", "model_fold0.ckpt")
    try:
        ck = torch.load(caminho, map_location="cpu", weights_only=True)
    except Exception:
        # O arquivo vem do Hugging Face (repositório público citado no artigo); precisa do modo completo do torch.load
        ck = torch.load(caminho, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    def sem_prefixo(k):
        for pref in ("model.", "module.", "net.", "backbone.", "encoder."):
            while k.startswith(pref):
                k = k[len(pref):]
        return k
    sd = {sem_prefixo(k): v for k, v in sd.items() if hasattr(v, "shape")}
    m = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(CLASSES))
    alvo = m.state_dict()
    compat = {k: v for k, v in sd.items() if k in alvo and tuple(v.shape) == tuple(alvo[k].shape)}
    corpo = [k for k in alvo if not k.startswith("head.fc")]
    carregados = [k for k in corpo if k in compat]
    print(f"convnext_ecg: {len(carregados)} de {len(corpo)} tensores do corpo carregados do checkpoint de ECG")
    assert len(carregados) >= 0.95 * len(corpo), "O checkpoint não bateu com a ConvNeXt-Tiny do timm. Avise no chat."
    m.load_state_dict(compat, strict=False)
    return m

def convnext_imagenet():
    """Controle: mesma arquitetura, pré-treinada só no ImageNet-22k."""
    return timm.create_model("convnext_tiny.fb_in22k", pretrained=True, num_classes=len(CLASSES))

VARIANTES = {"convnext_ecg": convnext_ecg, "convnext_imagenet": convnext_imagenet}'''

C4 = r'''# 4. Treino (mesma receita do notebook 02; checkpoints no Drive; parada antecipada pelo F1 da validação)
from sklearn.metrics import f1_score
EPOCAS_MAX, PACIENCIA, LR, WD = 25, 6, 1e-4, 0.05
usar_amp = DEVICE.type == "cuda"

def avaliar(modelo, loader, criterio):
    modelo.eval(); soma, ys, ps, probs = 0.0, [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, enabled=usar_amp):
                logits = modelo(x)
            soma += criterio(logits.float(), y).item() * len(y)
            ys += y.tolist(); ps += logits.argmax(1).tolist()
    return soma / len(ys), float(f1_score(ys, ps, average="macro")), ys, ps

def treinar(nome):
    pasta = SAIDA / nome; pasta.mkdir(exist_ok=True)
    ck_ultimo, ck_melhor = pasta / "ultimo.pt", pasta / "melhor.pt"
    semear()
    modelo = VARIANTES[nome]().to(DEVICE)
    criterio = nn.CrossEntropyLoss(weight=torch.tensor(PESOS, device=DEVICE))
    otim = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WD)
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)
    inicio, hist, melhor, sem = 0, [], -1.0, 0
    if ck_ultimo.exists():
        ck = torch.load(ck_ultimo, map_location=DEVICE, weights_only=False)
        modelo.load_state_dict(ck["modelo"]); otim.load_state_dict(ck["otimizador"])
        inicio, hist, melhor, sem = ck["epoca"] + 1, ck["historico"], ck["melhor_f1"], ck["sem_melhora"]
        print(f"{nome}: retomando da época {inicio}")
    dl_t, dl_v = carregador("treino", True), carregador("validacao")
    for ep in range(inicio, EPOCAS_MAX):
        if sem >= PACIENCIA:
            print(f"{nome}: parada antecipada"); break
        t0 = time.time(); modelo.train(); soma, n = 0.0, 0
        for x, y in dl_t:
            x, y = x.to(DEVICE), y.to(DEVICE)
            otim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=usar_amp):
                perda = criterio(modelo(x), y)
            escalador.scale(perda).backward(); escalador.step(otim); escalador.update()
            soma += perda.item() * len(y); n += len(y)
        pv, f1v, _, _ = avaliar(modelo, dl_v, criterio)
        if f1v > melhor:
            melhor, sem = f1v, 0
            torch.save({"modelo": modelo.state_dict(), "epoca": ep, "f1_val": f1v}, ck_melhor)
        else:
            sem += 1
        hist.append({"epoca": ep, "perda_treino": soma / n, "perda_val": pv, "f1_macro_val": f1v,
                     "segundos": time.time() - t0})
        torch.save({"modelo": modelo.state_dict(), "otimizador": otim.state_dict(), "epoca": ep,
                    "historico": hist, "melhor_f1": melhor, "sem_melhora": sem}, ck_ultimo)
        print(f"{nome} época {ep:2d} | perda {soma / n:.3f} / val {pv:.3f} | F1 val {f1v:.3f} | {time.time() - t0:.0f} s")
    del modelo; torch.cuda.empty_cache()
    return hist

historicos = {nome: treinar(nome) for nome in VARIANTES}'''

C5 = r'''# 5. Escolha pela VALIDAÇÃO (regra definida antes de ver os resultados, D35)
MARGEM = 0.02
f1_val = {"resnet18": RESNET["f1_macro_validacao"]}
for nome in VARIANTES:
    f1_val[nome] = round(float(torch.load(SAIDA / nome / "melhor.pt", map_location="cpu", weights_only=False)["f1_val"]), 4)
print("F1 macro na validação:", f1_val)
melhor_convnext = max(VARIANTES, key=lambda n: f1_val[n])
escolhido = melhor_convnext if f1_val[melhor_convnext] >= f1_val["resnet18"] + MARGEM else "resnet18"
print(f"Modelo escolhido para o site: {escolhido} "
      f"(troca só se uma ConvNeXt superar {f1_val['resnet18']} + {MARGEM} na validação)")'''

C6 = r'''# 6. TESTE: uma única vez por modelo, com comparação imagem a imagem contra a ResNet18
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from scipy.stats import binomtest
from math import sqrt
import torchvision

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    m = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - m, 3), round(c + m, 3)]

def md5(caminho):
    return hashlib.md5(Path(caminho).read_bytes()).hexdigest()

def prever(modelo, parte):
    modelo.eval().to(DEVICE); ps = []
    with torch.no_grad():
        for x, _ in carregador(parte):
            with torch.autocast(device_type=DEVICE.type, enabled=usar_amp):
                ps += modelo(x.to(DEVICE)).argmax(1).tolist()
    return ps

ys_teste = [IDX[c] for c in tab["teste"].classe]

# ResNet18 já avaliada no notebook 02: aqui só recuperamos as previsões dela, imagem a imagem (mesmo modelo)
rn = torchvision.models.resnet18(weights=None); rn.fc = nn.Linear(rn.fc.in_features, len(CLASSES))
rn.load_state_dict(torch.load(TREINO_02 / "melhor.pt", map_location="cpu", weights_only=False)["modelo"])
ps_resnet = prever(rn, "teste")
acc_rn = accuracy_score(ys_teste, ps_resnet)
print(f"ResNet18 no teste (recuperada): acurácia {acc_rn:.4f} (registrada: {RESNET['acuracia']})")

resultados_teste = {}
for nome in VARIANTES:
    arq, ck_md5 = SAIDA / nome / "resultado_teste.json", md5(SAIDA / nome / "melhor.pt")
    if arq.exists():
        r = json.loads(arq.read_text())
        assert r["checkpoint_md5"] == ck_md5, f"{nome}: o resultado salvo é de outro checkpoint. Avise no chat."
        print(f"{nome}: teste já avaliado antes; mostrando o resultado salvo.")
    else:
        m = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(CLASSES))
        ck = torch.load(SAIDA / nome / "melhor.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ck["modelo"])
        ps = prever(m, "teste")
        prec, sens, f1, sup = precision_recall_fscore_support(ys_teste, ps, labels=range(4), zero_division=0)
        mc = confusion_matrix(ys_teste, ps, labels=range(4))
        b = sum(1 for y, a, c in zip(ys_teste, ps_resnet, ps) if a == y and c != y)   # só a ResNet acertou
        c_ = sum(1 for y, a, c in zip(ys_teste, ps_resnet, ps) if a != y and c == y)  # só a ConvNeXt acertou
        r = {"checkpoint_md5": ck_md5, "epoca_escolhida": int(ck["epoca"]), "f1_macro_validacao": f1_val[nome],
             "n_teste": len(ys_teste), "acuracia": round(float(accuracy_score(ys_teste, ps)), 4),
             "f1_macro": round(float(f1_score(ys_teste, ps, average="macro")), 4),
             "por_classe": {cl: {"n": int(sup[i]), "precisao": round(float(prec[i]), 3),
                                 "sensibilidade": round(float(sens[i]), 3), "f1": round(float(f1[i]), 3),
                                 "sensibilidade_IC95_wilson": wilson(int(mc[i, i]), int(sup[i]))}
                            for i, cl in enumerate(CLASSES)},
             "matriz_confusao": {"linhas_real_colunas_previsto": CLASSES, "valores": mc.tolist()},
             "mcnemar_vs_resnet18": {"so_resnet_acertou": b, "so_convnext_acertou": c_,
                                     "p_valor": round(float(binomtest(min(b, c_), b + c_, 0.5).pvalue), 4) if b + c_ else 1.0}}
        arq.write_text(json.dumps(r, ensure_ascii=False, indent=1))
    resultados_teste[nome] = r
    print(f"{nome}: acurácia {r['acuracia']} | F1 macro {r['f1_macro']} | McNemar vs ResNet18: {r['mcnemar_vs_resnet18']}")
print(f"\nReferência ResNet18: acurácia {RESNET['acuracia']} | F1 macro {RESNET['f1_macro']}")'''

C7 = r'''# 7. Exportar para ONNX no formato do site (saídas "logits" e "mapa"; CAM exato, D5)
import onnxruntime as ort

class ConvNeXtCAM(nn.Module):
    """
    A cabeça da ConvNeXt é: média global -> LayerNorm -> camada linear. Para o CAM continuar exato,
    a normalização (com a média e o desvio do vetor médio) é aplicada ao mapa inteiro. Assim,
    a média do "mapa" exportado é exatamente o vetor que entra na camada linear.
    """
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        f = self.m.forward_features(x)
        p = f.mean((2, 3), keepdim=True)
        mu = p.mean(1, keepdim=True)
        var = ((p - mu) ** 2).mean(1, keepdim=True)
        n = self.m.head.norm
        mapa = (f - mu) / torch.sqrt(var + n.eps) * n.weight[None, :, None, None] + n.bias[None, :, None, None]
        logits = self.m.head.fc(mapa.mean((2, 3)))
        return logits, mapa

exportados = {}
for nome in VARIANTES:
    m = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(CLASSES)).eval()
    m.load_state_dict(torch.load(SAIDA / nome / "melhor.pt", map_location="cpu", weights_only=False)["modelo"])
    cam = ConvNeXtCAM(m).eval()
    x = torch.stack([ds["validacao"][i][0] for i in range(4)])
    with torch.no_grad():
        dif_cabeca = float((cam(x)[0] - m(x)).abs().max())
    print(f"{nome}: diferença entre a cabeça original e a do CAM: {dif_cabeca:.2e}")
    assert dif_cabeca < 1e-3
    arq = SAIDA / nome / "modelo_ecg.onnx"
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(cam, torch.zeros(1, 3, ALTURA, LARGURA), str(arq), input_names=["imagem"],
                      output_names=["logits", "mapa"], opset_version=17,
                      dynamic_axes={"imagem": {0: "lote"}, "logits": {0: "lote"}, "mapa": {0: "lote"}}, **extra)
    s = ort.InferenceSession(str(arq), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = cam(x)[0].numpy()
    dif = float(np.abs(s.run(["logits"], {"imagem": x.numpy()})[0] - ref).max())
    meta = {"modelo": f"ConvNeXt-Tiny ({nome}) + camada linear (D35)", "classes": CLASSES,
            "nomes": {"infarto": "Infarto do miocárdio", "batimento_anormal": "Batimento anormal",
                      "historico_infarto": "Histórico de infarto", "normal": "Normal"},
            "entrada": {"nome": "imagem", "largura": LARGURA, "altura": ALTURA, "canais": "RGB",
                        "formato": "NCHW float32", "media": MEDIA, "desvio": DESVIO},
            "onnx": arq.name, "onnx_md5": md5(arq), "opset": 17,
            "base": "Kaggle kanishkarathore1604/ecg-image (CC BY-NC 4.0), cópia da base Mendeley de Khan et al.",
            "pre_treino": ("fmenegui/pretrained_image_ecg_doc (CC BY 4.0), Dias et al., CinC 2024"
                           if nome == "convnext_ecg" else "timm convnext_tiny.fb_in22k (ImageNet-22k)"),
            "semente": SEMENTE, "data_exportacao": time.strftime("%Y-%m-%d")}
    (SAIDA / nome / "modelo_ecg.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    exportados[nome] = {"onnx_mb": round(arq.stat().st_size / 1e6, 1), "diferenca_onnx": dif}
    print(f"{nome}: ONNX {exportados[nome]['onnx_mb']} MB | diferença PyTorch x ONNX {dif:.2e}")
    assert dif < 1e-3'''

C8_PRE = "%%writefile /content/backend_site/modelo.py\n"

C9 = r'''# 9. O código do SITE lê o ONNX novo? Mesmo F1 na validação e tempo na CPU
sys.path.insert(0, "/content/backend_site")
import importlib, modelo as modelo_site
importlib.reload(modelo_site)
conferencia = {}
for nome in VARIANTES:
    ms = modelo_site.ModeloECG(SAIDA / nome / "modelo_ecg.onnx", SAIDA / nome / "modelo_ecg.json")
    ys, ps, tempos = [], [], []
    for _, r in tab["validacao"].iterrows():
        with Image.open(DADOS / r.arquivo) as im:
            img = im.convert("RGB")
        t0 = time.time(); p = ms.prever(img); tempos.append(time.time() - t0)
        ys.append(IDX[r.classe]); ps.append(p.indice)
    conferencia[nome] = {"f1_val_codigo_site": round(float(f1_score(ys, ps, average="macro")), 4),
                         "f1_val_treino": f1_val[nome], "segundos_por_imagem_cpu_colab": round(float(np.mean(tempos)), 2)}
    print(nome, conferencia[nome])'''

C10 = r'''# 10. Resumo para colar no chat
resumo = {
    "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    "f1_validacao": f1_val, "escolhido": escolhido, "margem": MARGEM,
    "epocas": {n: len(h) for n, h in historicos.items()},
    "segundos_por_epoca": {n: round(float(np.mean([e["segundos"] for e in h])), 1) if h else None
                           for n, h in historicos.items()},
    "historico_f1_val": {n: [round(e["f1_macro_val"], 3) for e in h] for n, h in historicos.items()},
    "resnet18_teste": {"acuracia": RESNET["acuracia"], "f1_macro": RESNET["f1_macro"], "recuperada": round(acc_rn, 4)},
    "teste": resultados_teste,
    "onnx": exportados,
    "conferencia_site": conferencia,
}
print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str))'''


def codigo(fonte: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": fonte.splitlines(keepends=True)}


def main() -> None:
    modelo_site = (RAIZ / "backend" / "modelo.py").read_text(encoding="utf-8")
    celulas = [
        {"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
        codigo(C1), codigo(C2), codigo(C3), codigo(C4), codigo(C5), codigo(C6), codigo(C7),
        codigo("# 8. Copiar o código do site (gerado automaticamente; não edite)\n"
               "import os\nos.makedirs('/content/backend_site', exist_ok=True)"),
        codigo(C8_PRE + modelo_site),
        codigo(C9), codigo(C10),
    ]
    nb = {"cells": celulas,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    SAIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gerado:", SAIDA)


if __name__ == "__main__":
    main()
