# Projeto: análise de imagens de ECG com IA (IFSC)

Aplicação web acadêmica da disciplina Projetos de Inovação com IA. Recebe a imagem de um ECG de 12 derivações, valida a qualidade, classifica alterações com uma CNN e explica o resultado (mapa de ativação, textos, chatbot e relatório em PDF). Desenvolvido por uma única pessoa. Entrega e apresentação por volta de 29/11/2026, com demonstração ao vivo.

## Leia antes de qualquer tarefa
- `docs/decisoes.md`: decisões aprovadas e pendentes. **Prevalece sobre qualquer outro texto em caso de conflito**, inclusive sobre este arquivo.
- `docs/prompt_mestre.md`: instruções completas e lista de etapas. Leia a seção da etapa atual antes de começá-la.
- `docs/cronograma.md`: etapa atual e prazos.
- `docs/requisitos.pdf`: requisitos da professora. Se não existir, peça à desenvolvedora.

## Regras de trabalho
1. **Aprovação explícita:** só avance de etapa com "Aprovado", "Pode continuar" ou "Autorizo a próxima etapa". "Entendi", "Revise" ou "Explique" não autorizam.
2. **Não antecipe etapas:** não implemente nada de etapas futuras.
3. **Planeje antes de codar:** no início de cada etapa, apresente um plano (arquivos que serão criados ou alterados) e espere aprovação.
4. **Decisões técnicas:** apresente alternativas, compare, recomende e aguarde. Registre a decisão em `docs/decisoes.md` só depois de aprovada.
5. **Transparência:** use os marcadores [FATO], [RECOMENDAÇÃO], [HIPÓTESE] e [PENDENTE]. Nunca invente métricas, resultados, testes ou fontes. Não diga que algo funciona só porque o código foi escrito: rode e mostre a saída.
6. **Código:** leia os arquivos antes de alterar, preserve o que funciona, rode `pytest tests/` após mudanças e liste os arquivos alterados.
7. **Revisor crítico:** antes de pedir aprovação, faça uma análise crítica identificada como tal. Não afirme que agentes independentes foram executados se não foram.
8. **Encerramento de etapa:** siga o formato da Regra 8 do prompt mestre.
9. **Git:** não faça commit nem push. Proponha a mensagem; a desenvolvedora faz o commit.
10. **Comunicação:** em português, didática, explicando jargões.

## Restrições técnicas
- Computador local com **4 GB de RAM e sem GPU**. Nunca treine modelos, instale PyTorch ou baixe bases de dados grandes na máquina local.
- Treino somente no Google Colab (GPU não garantida). O código de treino é escrito aqui e executado lá pela desenvolvedora. Salvar checkpoints no Google Drive.
- Execução local leve: inferência com ONNX Runtime na CPU.
- Back-end: Python + FastAPI. Front-end: HTML, CSS e JavaScript puro, sem framework. PDF: fpdf2.
- Chatbot: Gemini (plano gratuito), usado **somente** no chatbot. Nunca envie imagens ou dados pessoais ao Gemini; envie apenas o resultado estruturado da análise. Chave da API em `.env`, fora do Git e fora do front-end.
- Entrada: imagens no mesmo estilo das imagens da base (ECG impresso de 12 derivações).

## Escopo da IA (detalhes em `docs/decisoes.md`)
- **Base:** Kaggle `kanishkarathore1604/ecg-image` (licença CC BY-NC 4.0; cerca de 870 MB; pastas `train` e `test`). Zip salvo no Google Drive (`MyDrive/Zip IA/archive.zip`) e descompactado no Colab em `/content/ECG_DATA`. Citar a fonte original no trabalho.
- **Classes (4, uma por imagem, saída softmax):** infarto do miocárdio, batimento anormal, histórico de infarto e normal.
- Classificação direta da imagem com pré-processamento mínimo. A digitalização (imagem para sinal) está fora do MVP.
- **Dados verificados (11/11/2026):** os 3.951 arquivos da base têm só 491 imagens únicas (infarto 30, histórico de infarto 86, batimento anormal 233, normal 142). Todas as imagens do `test` original estão também no `train`. Por isso a divisão original **não é usada**.
- **Divisão:** remover duplicatas por hash (MD5), depois dividir as 491 imagens únicas em treino 70%, validação 15% e teste 15%, estratificado por classe, com semente fixa. Cada imagem aparece em uma única parte.
- **Treino simples:** CNN pré-treinada (transferência de aprendizado), aumento de dados leve só no treino, peso de classe para compensar o desequilíbrio. Sem validação cruzada.
- Métricas no teste: acurácia, matriz de confusão e precisão/sensibilidade por classe, com a ressalva de que o teste é pequeno (infarto terá cerca de 5 imagens).
- Não melhore métricas excluindo classes sem justificativa. Classes com desempenho ruim são documentadas, não escondidas.
- **Limitações a declarar no site, no PDF e na apresentação:** base pequena (491 imagens únicas) e desequilibrada; cópia da base Mendeley de Khan et al., provavelmente de um único centro; resultado da classe infarto pouco confiável; risco de o modelo aprender características do aparelho ou do papel em vez do traçado; "batimento anormal" não identifica qual alteração existe; a classe "infarto" reproduz o rótulo da base e não confirma um infarto em andamento.
- Texto do aviso fixo exibido quando a classe prevista for infarto: aprovado em D33 (`backend/textos.py`).

## Regras clínicas, privacidade e segurança
- Ferramenta experimental e educacional; **não é diagnóstico**. O aviso aparece na interface, no PDF e no chatbot.
- Não indicar conduta médica. O resultado nunca substitui avaliação profissional.
- Imagens processadas em memória: sem banco de dados, sem gravar imagens, sem registrar imagens ou resultados em logs.
- Dados de saúde são sensíveis (LGPD, art. 5º, II). Na demonstração, usar apenas ECGs de bases públicas.
- Validar uploads (tipo, tamanho e número de pixels) e limitar requisições.
