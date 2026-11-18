# Análise de imagens de ECG com Inteligência Artificial

Projeto acadêmico da disciplina **Projetos de Inovação com IA (IFSC)**.

Aplicação web que recebe a imagem de um ECG de 12 derivações (no mesmo estilo das imagens da base de treino), verifica a qualidade da imagem e usa uma rede neural para classificá-la em **uma** de quatro classes: infarto do miocárdio, batimento anormal, histórico de infarto ou normal.

> **Aviso:** ferramenta **acadêmica e educacional**. Não é um dispositivo médico, não foi validada clinicamente e não substitui a avaliação de um profissional de saúde. Um resultado "normal" **não** significa que o coração está saudável.

## Como executar (5 comandos)

Pré-requisitos: [Python 3.12](https://www.python.org/downloads/) e [Git](https://git-scm.com/downloads). Não precisa de GPU: o modelo treinado já está no repositório e roda na CPU. Comandos para o PowerShell do Windows:

```powershell
git clone https://github.com/milenafeix-afk/ecg-ia.git
cd ecg-ia
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

Depois, abra **http://localhost:8000** no navegador. A documentação automática da API fica em http://localhost:8000/docs.

- **Linux ou macOS:** troque `.venv\Scripts\python` por `.venv/bin/python`.
- **Imagens para testar:** use imagens da base pública (Kaggle `kanishkarathore1604/ecg-image`). As imagens da base não ficam no repositório por causa da licença.
- **Chatbot (opcional):** copie `.env.example` para `.env` e preencha `GEMINI_API_KEY` com uma chave gratuita do Google AI Studio. Sem a chave, todo o resto funciona e o chat avisa que não está configurado.

## Status

| Módulo | Situação |
|---|---|
| Verificação da base do Kaggle | Feita: 3.951 arquivos, 491 imagens únicas (D20) |
| Preparação dos dados e treino (Colab) | ResNet18 (notebook 02, 11/11/2026) e comparação com ConvNeXt (caderno 04, 18/11/2026). Modelo do site em `models/` |
| Controle de qualidade da imagem | Calibrado com as 491 imagens reais (caderno 03): aceita 491/491 e recusa 240/240 versões estragadas (D32) |
| API (FastAPI) | Implementada; testes automáticos e conferência com o modelo real |
| Mapa de ativação (CAM), PDF e chatbot | Implementados e testados. O chatbot precisa da chave do Gemini |
| Front-end | Implementado e conferido no navegador com o modelo real |

## API

| Método e rota | O que faz |
|---|---|
| `GET /api/saude` | Situação do servidor, do modelo e do chatbot |
| `GET /api/modelo` | Descrição do modelo, divisão dos dados e métricas do teste |
| `POST /api/analisar?rotacao=0&recorte=x0,y0,x1,y1` | Recebe a imagem (PNG/JPEG) **no corpo** da requisição e devolve JSON: qualidade, classe, pontuações, mapa de calor, avisos |
| `POST /api/relatorio?rotacao=0` | Mesma entrada; devolve o relatório em PDF |
| `POST /api/chat` | `{contexto, pergunta, historico}` → resposta do chatbot |

A imagem vai no corpo da requisição (não como formulário) para o servidor nunca gravá-la em arquivo temporário.

## Modelo e resultados

O site usa uma **ConvNeXt-Tiny** pré-treinada no ImageNet-22k e ajustada às 4 classes (D35 a D37). Ela foi escolhida, pela validação, entre três candidatas treinadas com a mesma divisão dos dados:

| Modelo | F1 macro na validação | Acurácia no teste | F1 macro no teste |
|---|---|---|---|
| ResNet18 (ImageNet) | 0,916 | 93,2% (69/74) | 0,867 |
| ConvNeXt-Tiny pré-treinada em imagens de ECG ([fmenegui/pretrained_image_ecg_doc](https://huggingface.co/fmenegui/pretrained_image_ecg_doc)) | 0,857 | 90,5% (67/74) | 0,761 |
| **ConvNeXt-Tiny (ImageNet-22k), modelo do site** | **0,941** | **95,9% (71/74)** | **0,931** |

Resultados por classe do modelo do site, medidos uma única vez em 74 imagens que o modelo não viu no treino. O teste é pequeno: os intervalos de confiança são largos, e a diferença para a ResNet18 não é estatisticamente comprovada (McNemar, p = 0,50).

| Classe | Imagens | Precisão | Sensibilidade | IC 95% da sensibilidade |
|---|---|---|---|---|
| Infarto do miocárdio | 4 | 1,00 | 0,75 | 0,30 a 0,95 |
| Batimento anormal | 35 | 1,00 | 0,94 | 0,81 a 0,98 |
| Histórico de infarto | 13 | 0,81 | 1,00 | 0,77 a 1,00 |
| Normal | 22 | 1,00 | 1,00 | 0,85 a 1,00 |

**Precisão:** das vezes em que o modelo disse a classe, quantas estavam certas. **Sensibilidade:** dos exemplos da classe, quantos o modelo encontrou. Os pesos do modelo ficam divididos em dois arquivos `.bin` (limite de 100 MB do GitHub); o resultado é idêntico ao do arquivo original.

## Classes avaliadas

Quatro classes, uma por imagem: **infarto do miocárdio**, **batimento anormal**, **histórico de infarto** e **normal**. São os rótulos da própria base. Detalhes e histórico das decisões em [`docs/decisoes.md`](docs/decisoes.md) (D17 a D20).

## Estrutura

```
backend/     API própria (FastAPI): qualidade, modelo + CAM, chatbot, PDF
frontend/    Interface web (HTML, CSS e JavaScript puro)
models/      Modelo exportado (ONNX) e metadados
training/    Código e notebooks do Colab
tests/       Testes automatizados
docs/        Decisões técnicas, requisitos e cronograma (docs/arquivo/: documentos fora do MVP)
```

## Como rodar os testes

```bash
.venv\Scripts\python -m pytest tests/
```

Os testes da API usam um **modelo falso** (pesos aleatórios, criado em `tests/conftest.py`) e ECGs **sintéticos** (`tests/imagens_teste.py`). Eles verificam o funcionamento do software, não a qualidade da IA.

## Dados

Base do Kaggle [`kanishkarathore1604/ecg-image`](https://www.kaggle.com/datasets/kanishkarathore1604/ecg-image), licença CC BY-NC 4.0 (uso não comercial). É uma cópia da base de imagens de ECG publicada no Mendeley Data por Khan et al., que deve ser citada como fonte original. Os dados **não** ficam no repositório: o zip fica no Google Drive e é usado no Colab.

A base tem 3.951 arquivos, mas só 491 imagens únicas, e as imagens do `test` original também estão no `train`. Por isso a divisão original não é usada: as duplicatas são removidas e as 491 imagens são divididas em treino, validação e teste (70/15/15), estratificado por classe (D20).
