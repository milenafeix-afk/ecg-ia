# Cronograma (20 dias)

Início: 10/11/2026. Entrega e apresentação: por volta de 29/11/2026.

**Regra da disciplina:** pelo menos 5 commits por estudante, em 3 semanas diferentes. As três semanas do projeto são 10–15/11, 16–22/11 e 23–29/11. **É obrigatório ter commits ainda na semana de 10–15/11.** Meta: um commit por dia de trabalho.

**Mudança de 11/11/2026 (D17 a D20):** a base passou a ser a do Kaggle `kanishkarathore1604/ecg-image`, que já traz as imagens. O gerador de imagens e a PTB-XL saem do MVP, e o teste com fotos reais fica fora do MVP ([protocolo arquivado](arquivo/protocolo_fotos_reais.md)).

**Situação em 16/11/2026 (D23, execução contínua):** API, controle de qualidade, CAM, PDF, chatbot e front-end implementados e testados com um modelo falso e imagens sintéticas. **17/11/2026:** modelo treinado (em 11/11) colocado em `models/` e testado no site (D30); controle de qualidade calibrado e confirmado nas 491 imagens reais (D31–D32). **Falta:** chave do Gemini; Git e commits; testes do sistema com o modelo real; documentação final e slides.

| Dia | Data | Etapa | Entrega | Situação |
|---|---|---|---|---|
| 1 | 10/11 | Configuração + viabilidade | Repositório, gerador de imagens, testes, notebook de viabilidade | Em andamento |
| 2–3 | 11–12/11 | 5 (dados) + 3 | Verificação da base por hash (D20); notebook de preparação dos dados e treino; tela de upload | — |
| 4–6 | 13–15/11 | 5 (modelo) + 4 | Treino no Colab, avaliação no teste, exportação ONNX; controle de qualidade e sugestão de área | — |
| **6** | **15/11** | **Decisão** | Revisão das classes com base nos resultados, documentada | — |
| 7–8 | 16–17/11 | 6 | API real com testes | — |
| 9–10 | 18–19/11 | 3 + 8 | Front-end integrado | — |
| 11 | 20/11 | 7 | Mapa de ativação + textos | — |
| 12 | 21/11 | 7 | PDF | — |
| 13 | 22/11 | 7 | Chatbot | — |
| 14 | 23/11 | 8 | Integração completa | — |
| 15 | 24/11 | 9 | Testes do sistema (o teste com fotos reais está fora do MVP) | — |
| 16–17 | 25–26/11 | 9 | **Margem:** correções e testes | — |
| 18 | 27/11 | 10 | README final, cartão do modelo | — |
| 19 | 28/11 | 10 | Slides, ensaio, vídeo de backup | — |
| 20 | 29/11 | — | **Margem** e entrega | — |
