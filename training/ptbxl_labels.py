"""
Rótulos e partições da PTB-XL para as classes do projeto.

Cada registro da PTB-XL tem o campo `scp_codes`, um dicionário
{código SCP-ECG: likelihood}. A likelihood vai de 0 a 100, e 0 significa
"desconhecida" (comum em códigos de ritmo, como AFIB).

Formato multirrótulo: cada classe vira uma coluna 0/1 independente.
Um exame pode ter BRD e BAV de 1º grau ao mesmo tempo.
"""

from __future__ import annotations

import ast

import pandas as pd

# Classes aprovadas (seleção inicial; a final depende dos dados).
CLASSES = {
    "BRD_completo": "CRBBB",   # bloqueio completo de ramo direito
    "BRE_completo": "CLBBB",   # bloqueio completo de ramo esquerdo
    "BAV_1grau": "1AVB",       # bloqueio atrioventricular de 1º grau
    "FA": "AFIB",              # fibrilação atrial
}

# Códigos parecidos com as classes. Entram como NEGATIVOS, mas são
# contados à parte porque podem confundir o modelo (ex.: flutter x FA).
CONFUSORES = {
    "IRBBB": "BRD incompleto",
    "ILBBB": "BRE incompleto",
    "AFLT": "flutter atrial",
    "PACE": "ritmo de marca-passo",
    "WPW": "Wolff-Parkinson-White",
}

TREINO, VALIDACAO, TESTE = list(range(1, 9)), [9], [10]


def parse_scp(valor) -> dict:
    """Converte o texto "{'NORM': 100.0, 'SR': 0.0}" em dicionário."""
    if isinstance(valor, dict):
        return valor
    return ast.literal_eval(valor)


def make_labels(df: pd.DataFrame, min_likelihood: float = 0.0) -> pd.DataFrame:
    """
    Cria uma coluna 0/1 por classe.

    min_likelihood = 0   -> código presente com qualquer likelihood
                            (inclui 0 = desconhecida)
    min_likelihood = 100 -> só quando o anotador teve certeza total
                            (exclui os códigos de ritmo com likelihood 0)
    """
    scp = df["scp_codes"].map(parse_scp)
    out = pd.DataFrame(index=df.index)
    for nome, codigo in CLASSES.items():
        out[nome] = scp.map(
            lambda d, c=codigo: int(c in d and (min_likelihood == 0 or d[c] >= min_likelihood)))
    return out


def particao(fold: int) -> str:
    """Grupos 1-8 treino, 9 validação, 10 teste (recomendação dos autores)."""
    if fold in TREINO:
        return "treino"
    if fold in VALIDACAO:
        return "validacao"
    if fold in TESTE:
        return "teste"
    raise ValueError(f"strat_fold inválido: {fold}")
