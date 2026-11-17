"""
Testes da lógica de rótulos com linhas FICTÍCIAS no formato da PTB-XL.
Não usam dados reais: verificam apenas as regras de conversão.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from ptbxl_labels import make_labels, particao  # noqa: E402

FAKE = pd.DataFrame({
    "scp_codes": [
        "{'NORM': 100.0, 'SR': 0.0}",               # sem alteração avaliada
        "{'CRBBB': 100.0, '1AVB': 50.0}",           # duas alterações
        "{'AFIB': 0.0}",                            # ritmo com likelihood 0
        "{'IRBBB': 100.0}",                         # BRD INCOMPLETO
        "{'CLBBB': 80.0, 'AFLT': 0.0}",             # BRE + flutter
    ],
    "strat_fold": [1, 8, 9, 10, 5],
})


def test_multirrotulo_e_likelihood_zero():
    y = make_labels(FAKE)
    assert y.loc[0].sum() == 0
    assert y.loc[1, "BRD_completo"] == 1 and y.loc[1, "BAV_1grau"] == 1
    assert y.loc[2, "FA"] == 1                       # likelihood 0 conta como presente


def test_incompleto_e_flutter_sao_negativos():
    y = make_labels(FAKE)
    assert y.loc[3, "BRD_completo"] == 0             # IRBBB não é CRBBB
    assert y.loc[4, "FA"] == 0                       # flutter não é FA
    assert y.loc[4, "BRE_completo"] == 1


def test_likelihood_minima_100():
    y = make_labels(FAKE, min_likelihood=100)
    assert y.loc[1, "BRD_completo"] == 1
    assert y.loc[1, "BAV_1grau"] == 0                # 50 < 100
    assert y.loc[2, "FA"] == 0                       # 0 = desconhecida, excluída


def test_particoes():
    assert [particao(f) for f in (1, 8, 9, 10)] == ["treino", "treino", "validacao", "teste"]


if __name__ == "__main__":
    falhas = 0
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            try:
                fn()
                print(f"OK    {nome}")
            except AssertionError as e:
                falhas += 1
                print(f"FALHA {nome}: {e}")
    sys.exit(1 if falhas else 0)
