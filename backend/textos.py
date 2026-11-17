"""
Textos fixos exibidos na interface, no PDF e enviados como contexto ao chatbot.

Ficam num único lugar para que interface, PDF e chatbot digam a mesma coisa.
Escritos para leigos; nenhum texto indica conduta médica.
"""

AVISO_GERAL = (
    "Ferramenta experimental e educacional, feita para um trabalho acadêmico. "
    "Não é diagnóstico, não foi validada clinicamente e não substitui a avaliação de um profissional de saúde."
)

# [PENDENTE] Texto provisório, redigido em 16/11/2026: precisa da aprovação da desenvolvedora (CLAUDE.md).
AVISO_INFARTO = (
    "Atenção: o modelo associou esta imagem à classe \"infarto do miocárdio\" da base de treino. "
    "Isso NÃO confirma um infarto: o modelo é experimental, a classe tem poucos exemplos e o resultado dela "
    "é pouco confiável. Se uma pessoa estiver com dor no peito, falta de ar ou mal-estar neste momento, "
    "não espere por esta ferramenta: procure atendimento de emergência (SAMU 192)."
)

AVISO_PONTUACAO = (
    "As porcentagens são as pontuações do modelo (saída softmax). Elas somam 100% e mostram o quanto o modelo "
    "prefere cada classe, mas não são a probabilidade real de a pessoa ter a condição."
)

AVISO_MAPA = (
    "O mapa de calor (CAM) mostra as regiões da imagem que mais aumentaram a pontuação da classe escolhida. "
    "Ele não prova o motivo clínico da classificação: o modelo pode ter olhado para partes que não têm "
    "significado médico, como a grade, textos ou marcas do papel."
)

LIMIAR_CONFIANCA_BAIXA = 0.5

CLASSES = {
    "infarto": {
        "nome": "Infarto do miocárdio",
        "explicacao": (
            "Na base de treino, esta classe reúne ECGs rotulados como infarto do miocárdio. Infarto é a morte "
            "de parte do músculo do coração por falta de sangue. No ECG, pode aparecer como alterações do "
            "segmento ST, da onda T e ondas Q. O modelo não identifica qual dessas alterações existe, nem "
            "quando o infarto aconteceu."
        ),
    },
    "batimento_anormal": {
        "nome": "Batimento anormal",
        "explicacao": (
            "Na base de treino, esta classe reúne ECGs com batimentos considerados anormais (por exemplo, "
            "batimentos fora do ritmo esperado). A classe é ampla: o modelo NÃO informa qual alteração existe."
        ),
    },
    "historico_infarto": {
        "nome": "Histórico de infarto",
        "explicacao": (
            "Na base de treino, esta classe reúne ECGs de pessoas que já tiveram um infarto. Um infarto antigo "
            "pode deixar marcas no ECG, como ondas Q. O modelo não mede essas marcas: ele reconhece padrões "
            "parecidos com os das imagens desta classe."
        ),
    },
    "normal": {
        "nome": "Normal",
        "explicacao": (
            "Na base de treino, esta classe reúne ECGs rotulados como normais. Um resultado \"normal\" quer "
            "dizer só que a imagem se parece mais com as imagens normais da base. NÃO quer dizer que o "
            "coração está saudável."
        ),
    },
}

LIMITACOES = [
    "Base pequena (491 imagens únicas) e desequilibrada: a classe infarto tem só 30 imagens.",
    "A base é uma cópia da base Mendeley de Khan et al., provavelmente de um único centro.",
    "O resultado da classe infarto é pouco confiável (poucos exemplos para treinar e testar).",
    "O modelo pode ter aprendido características do aparelho ou do papel em vez do traçado.",
    "\"Batimento anormal\" não identifica qual alteração existe.",
    "A classe \"infarto\" reproduz o rótulo da base e não confirma um infarto em andamento.",
    "O modelo só foi treinado com imagens no estilo da base (ECG impresso de 12 derivações). "
    "Fotos ou outros formatos podem dar resultados sem sentido.",
]

CONFIANCA_BAIXA = (
    "A pontuação mais alta ficou abaixo de 50%: o modelo ficou indeciso entre as classes. "
    "Trate este resultado com ainda mais cautela."
)
