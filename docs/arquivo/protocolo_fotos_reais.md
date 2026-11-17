# Protocolo do teste com fotografias reais

**Por que existe:** o modelo será treinado com imagens sintéticas. O desempenho nelas **não** vale para fotos de celular. Este teste mede essa diferença com honestidade. Ele foi definido **antes** do treino, para que não seja ajustado depois de ver os resultados.

## O que este teste mede e o que ele não mede

- **Mede:** a perda de desempenho causada pela fotografia (luz, ângulo, desfoque, compressão).
- **Não mede:** a diferença entre aparelhos de ECG reais. As folhas são impressas pelo nosso gerador, então o layout é sempre o nosso. Essa limitação será declarada na apresentação.

## Seleção dos exames

- Somente do **grupo 10 (teste)** da PTB-XL, que nunca é usado no treino nem nos ajustes.
- Sorteio com semente fixa: até **8 positivos por classe** e **10 exames sem nenhuma das 4 classes**, num total aproximado de 40 exames.
- Os ajustes de limiares do controle de qualidade usam fotos de exames do **grupo 9**, nunca do grupo 10.

## Impressão

- Gerar cada exame em alta resolução (`px_per_mm` de pelo menos 12) e imprimir em A4 paisagem em **escala 100%**. A página tem 270 × 180 mm e cabe no A4 (297 × 210 mm).
- Conferir com uma régua: 5 quadrados grandes devem medir 25 mm.

## Fotografia

Cada folha é fotografada em 3 condições, totalizando cerca de 120 fotos:

1. **Boa:** luz natural ou branca, câmera paralela ao papel.
2. **Ângulo:** inclinação moderada (cerca de 15 a 20°).
3. **Luz fraca ou sombra:** ambiente com pouca luz ou sombra parcial sobre o papel.

Registrar em uma planilha: arquivo da foto, `ecg_id`, condição, celular usado.

## Análise

1. Passar cada foto pelo pipeline completo do sistema (controle de qualidade → recorte → modelo).
2. Registrar a **taxa de rejeição** do controle de qualidade por condição.
3. Para as fotos aceitas: sensibilidade e especificidade por classe, com IC 95% de Wilson.
4. Comparar com o desempenho do modelo nas imagens sintéticas **dos mesmos exames**.
5. **Proibido:** retreinar o modelo, ou mudar temperatura e limiares, com base nessas fotos. Elas são usadas uma única vez.

## Limitação conhecida

Com cerca de 8 positivos por classe, os intervalos de confiança serão largos (por exemplo, 6 de 8 dá IC 95% de cerca de 0,41–0,93). O teste serve para **detectar quedas grandes** de desempenho, não para estimar o desempenho com precisão.
