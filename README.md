# Análise de imagens de ECG com Inteligência Artificial

Projeto acadêmico da disciplina **Projetos de Inovação com IA (IFSC)**.

Aplicação web que recebe a imagem de um ECG de 12 derivações (no mesmo estilo das imagens da base de treino), verifica a qualidade da imagem e usa uma rede neural para classificá-la em **uma** de quatro classes: infarto do miocárdio, batimento anormal, histórico de infarto ou normal.

> **Aviso:** ferramenta **acadêmica e educacional**. Não é um dispositivo médico, não foi validada clinicamente e não substitui a avaliação de um profissional de saúde. Um resultado "normal" **não** significa que o coração está saudável.

## Status

🚧 **Em desenvolvimento.** Sistema completo e funcionando com o modelo treinado e o controle de qualidade calibrado. Faltam a chave do chatbot, o Git e a documentação final.

| Módulo | Situação |
|---|---|
| Verificação da base do Kaggle | Feita: 3.951 arquivos, 491 imagens únicas (D20) |
| Preparação dos dados e treino (Colab) | Feito em 11/11/2026 (`training/notebooks/02_preparo_e_treino.ipynb`). Modelo em `models/` |
| Controle de qualidade da imagem | Calibrado com as 491 imagens reais (caderno 03): aceita 491/491 e recusa 240/240 versões estragadas (D32) |
| API (FastAPI) | Implementada e testada com um modelo falso de teste |
| Mapa de ativação (CAM), PDF e chatbot | Implementados e testados. O chatbot precisa da chave do Gemini |
| Front-end | Implementado e conferido no navegador com o modelo falso |
| Gerador de imagens sintéticas | Usado só nos testes automáticos (fora do MVP desde D17) |

## Como executar (Windows)

1. Instale o Python 3.12 e, na pasta do projeto, crie o ambiente: `python -m venv .venv`
2. Instale as dependências: `.venv\Scripts\python -m pip install -r requirements.txt`
3. Coloque o modelo em `models/`: `modelo_ecg.onnx`, `modelo_ecg.json` e, se quiser as métricas na tela e no PDF, `resultado_teste.json` (gerados pelo notebook 02 no Google Drive, em `MyDrive/ecg-ia/treino_02/`).
4. (Opcional, para o chatbot) Copie `.env.example` para `.env` e preencha `GEMINI_API_KEY`.
5. Inicie o servidor: `.venv\Scripts\python -m uvicorn backend.app:app --port 8000` e abra http://localhost:8000

Sem o modelo, o site abre e faz só o controle de qualidade. A documentação automática da API fica em http://localhost:8000/docs.

## API

| Método e rota | O que faz |
|---|---|
| `GET /api/saude` | Situação do servidor, do modelo e do chatbot |
| `GET /api/modelo` | Descrição do modelo, divisão dos dados e métricas do teste |
| `POST /api/analisar?rotacao=0&recorte=x0,y0,x1,y1` | Recebe a imagem (PNG/JPEG) **no corpo** da requisição e devolve JSON: qualidade, classe, pontuações, mapa de calor, avisos |
| `POST /api/relatorio?rotacao=0` | Mesma entrada; devolve o relatório em PDF |
| `POST /api/chat` | `{contexto, pergunta, historico}` → resposta do chatbot |

A imagem vai no corpo da requisição (não como formulário) para o servidor nunca gravá-la em arquivo temporário.

## Resultados no conjunto de teste

Medidos uma única vez, em 74 imagens que o modelo não viu no treino (D30). O teste é pequeno: os intervalos de confiança são largos.

| Classe | Imagens | Precisão | Sensibilidade | IC 95% da sensibilidade |
|---|---|---|---|---|
| Infarto do miocárdio | 4 | 0,50 | 0,75 | 0,30 a 0,95 |
| Batimento anormal | 35 | 1,00 | 0,89 | 0,74 a 0,95 |
| Histórico de infarto | 13 | 0,87 | 1,00 | 0,77 a 1,00 |
| Normal | 22 | 1,00 | 1,00 | 0,85 a 1,00 |

Acurácia 93,2% (69 de 74) e F1 macro 0,867. **Precisão:** das vezes em que o modelo disse a classe, quantas estavam certas. **Sensibilidade:** dos exemplos da classe, quantos o modelo encontrou.

## Classes avaliadas

Quatro classes, uma por imagem: **infarto do miocárdio**, **batimento anormal**, **histórico de infarto** e **normal**. São os rótulos da própria base. Detalhes e histórico das decisões em [`docs/decisoes.md`](docs/decisoes.md) (D17 a D20).

## Estrutura

```
backend/     API própria (FastAPI): qualidade, modelo + CAM, chatbot, PDF
frontend/    Interface web (HTML, CSS e JavaScript puro)
models/      Modelo exportado (ONNX) e metadados
training/    Código e notebooks do Colab
tests/       Testes automatizados
docs/        Decisões técnicas e cronograma (docs/arquivo/: documentos fora do MVP)
```

## Como rodar os testes atuais

```bash
.venv\Scripts\python -m pytest tests/
```

Os testes da API usam um **modelo falso** (pesos aleatórios, criado em `tests/conftest.py`) e ECGs **sintéticos** (`tests/imagens_teste.py`). Eles verificam o funcionamento do software, não a qualidade da IA.

## Dados

Base do Kaggle [`kanishkarathore1604/ecg-image`](https://www.kaggle.com/datasets/kanishkarathore1604/ecg-image), licença CC BY-NC 4.0 (uso não comercial). É uma cópia da base de imagens de ECG publicada no Mendeley Data por Khan et al., que deve ser citada como fonte original. Os dados **não** ficam no repositório: o zip fica no Google Drive e é usado no Colab.

A base tem 3.951 arquivos, mas só 491 imagens únicas, e as imagens do `test` original também estão no `train`. Por isso a divisão original não é usada: as duplicatas são removidas e as 491 imagens são divididas em treino, validação e teste (70/15/15), estratificado por classe (D20).
