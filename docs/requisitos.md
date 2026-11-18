# Requisitos do trabalho final (transcrição)

Instituto Federal de Santa Catarina. Projetos de Inovação com IA. Trabalho Final, Profa. Lara P. Z. B. Oberderfer.
Texto colado pela desenvolvedora no chat em 17/11/2026.

## 1. O desafio
Desenvolver uma aplicação web inovadora e funcional que resolva um problema real vivenciado no câmpus escolar, na cidade de Chapecó ou na comunidade regional, conectando recursos modernos de inteligência artificial a uma arquitetura full stack integrada.

## 2. Requisitos obrigatórios
- **Back-end estruturado com API própria:** serviços desenvolvidos pela equipe (rotas e endpoints autorais) fornecendo dados em JSON.
- **Front-end integrado:** interface web dinâmica consumindo ativamente a API interna desenvolvida.
- **Módulo funcional de inteligência artificial:** ao menos 1 recurso prático integrado (geração de texto, classificação semântica, visão computacional, processamento de áudio ou modelos preditivos).
- **MVP executável:** protótipo pronto para demonstração ao vivo e sem dependência de simulações em tela.
- **Versionamento profissional:** repositório remoto (Git/GitHub) contendo histórico real de commits dos integrantes.

## 3. Formato de entrega
1. **Pitch com demonstração ao vivo (5 minutos cravados).** Sequência obrigatória: problema identificado → solução proposta → papel da IA → arquitetura técnica → demo real do MVP funcionando.
2. **Repositório Git/GitHub:** código-fonte limpo e versionado; README.md objetivo com instruções claras para rodar a aplicação em até 5 passos.

## 4. Cronograma sugerido
| Etapa | Prazo | Entrega esperada |
|---|---|---|
| Proposta do problema e ideia do MVP | Semana 1 | Documento de 1 página delimitando a dor real e a solução |
| Wireframe + definição da IA | Semana 2 | Esboço das interfaces e seleção das bibliotecas/APIs de IA |
| Back-end: API própria | Semana 3 | Endpoints construídos e respondendo em JSON |
| Front-end integrado | Semana 4 | Telas web dinâmicas consumindo a API própria via requisições |
| Integração da IA + testes finais | Semana 5 | Módulo inteligente incorporado ao fluxo do MVP |
| Pitch + demonstração pública | Semana 6 | Apresentação ao vivo de 5 minutos e envio do repositório |

## 5. Critérios de avaliação
Nota final = nota coletiva (7,0) + nota individual (3,0).

**Bloco A, nota coletiva (7,0):**
| Critério | Detalhamento | Pontos |
|---|---|---|
| Pitch e demonstração ao vivo | Clareza narrativa (problema → demo), síntese nos 5 minutos e fluidez da aplicação real | 2,5 |
| Funcionalidade de IA integrada | IA plenamente ativa, funcional e relevante para o problema central | 1,5 |
| API própria + consumo no front-end | Back-end autoral devolvendo JSON e front-end integrado via requisições assíncronas | 1,5 |
| Repositório e documentação | Histórico consistente no Git/GitHub e README reproduzível em até 5 comandos | 0,75 |
| Inovação e impacto prático | Originalidade técnica e relevância prática para o público-alvo | 0,75 |

**Bloco B, nota individual (3,0), avaliada pelos commits:**
| Critério | Detalhamento | Pontos |
|---|---|---|
| Regularidade de contribuição | Mínimo de 5 commits em pelo menos 3 semanas diferentes do cronograma (penaliza commits concentrados na véspera) | 1,0 |
| Qualidade dos commits | Commits atômicos (uma mudança por commit) com mensagens descritivas e prefixo (feat:, fix:, docs:, refactor:) | 1,0 |
| Autoria e participação real | user.name e user.email configurados, autoria verificável e contribuição equilibrada (sem commits em massa de uma única pessoa) | 1,0 |

Verificação: `git shortlog -sne`, `git log --author="nome do estudante"` e a aba Insights > Contributors do GitHub. Menos de 5 commits, ou autoria não verificável, zera o bloco B.

## 6. Dicas práticas
- Comece pela dor: a IA existe para sanar a dor, não para ser adereço.
- API própria consumida no front-end via fetch ou axios.
- Treine o relógio: cerca de 2 min de contexto e 3 min de sistema ao vivo.
- README testável: clone o próprio repositório em outra pasta e confira se o passo a passo funciona de primeira.

## 7. Itens proibidos
- Templates de terceiros prontos sem lógica própria no front-end ou no back-end.
- Módulo de IA simulado com respostas estáticas (mock falso ou texto fixo).
- Front-end mockado que não chama a API do grupo.
- Links quebrados, projeto sem repositório versionado ou recusa da demonstração em tempo real.
