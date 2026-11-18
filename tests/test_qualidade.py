"""Etapa 4: validação do arquivo e controle de qualidade (imagens sintéticas)."""

import io

import pytest
from PIL import Image

import imagens_teste as it
from backend import config
from backend.qualidade import ErroImagem, aplicar_ajustes, avaliar_qualidade, carregar_imagem


@pytest.fixture(scope="module")
def ecg():
    return it.ecg_sintetico()


def codigos(q):
    return {p["codigo"] for p in q.problemas}


def test_ecg_sintetico_aprovado(ecg):
    q = avaliar_qualidade(ecg)
    assert q.aprovada, q.problemas
    assert q.medidas["faixas"] == 4          # 3 faixas de derivações + tira de ritmo
    assert q.sugestao_recorte is None


@pytest.mark.parametrize("nome,fabricar,esperado", [
    ("em_branco", lambda e: it.em_branco(), "sem_tracado"),
    ("ruido", lambda e: it.ruido(), "poucas_faixas"),
    ("desfocada", it.desfocada, "desfocada"),
    ("escura", it.escura, "escura"),
    ("retrato", lambda e: e.rotate(90, expand=True), "retrato"),
])
def test_imagens_ruins_recusadas(ecg, nome, fabricar, esperado):
    q = avaliar_qualidade(fabricar(ecg))
    assert not q.aprovada
    assert esperado in codigos(q)


@pytest.mark.parametrize("semente,clara", [(0, False), (1, False), (2, True)])
def test_foto_que_nao_e_ecg_recusada(semente, clara):
    """Achado da desenvolvedora em 17/11: uma foto de turma passava no controle (D34)."""
    q = avaliar_qualidade(it.foto_cartao(semente, clara))
    assert not q.aprovada
    assert "nao_parece_ecg" in codigos(q) or "poucas_faixas" in codigos(q)


def test_bordas_geram_sugestao_de_recorte(ecg):
    q = avaliar_qualidade(it.com_bordas(ecg, 250))
    assert q.aprovada
    x0, y0, x1, y1 = q.sugestao_recorte
    largura, altura = ecg.width + 500, ecg.height + 500
    assert abs(x0 - 250 / largura) < 0.02 and abs(x1 - (250 + ecg.width) / largura) < 0.02
    assert abs(y0 - 250 / altura) < 0.02 and abs(y1 - (250 + ecg.height) / altura) < 0.02


def test_girar_corrige_retrato(ecg):
    retrato = ecg.rotate(90, expand=True)
    assert avaliar_qualidade(aplicar_ajustes(retrato, 90)).aprovada


def test_recorte_aplicado(ecg):
    img = aplicar_ajustes(ecg, 0, [0.0, 0.0, 0.5, 0.5])
    assert img.size == (round(ecg.width * 0.5), round(ecg.height * 0.5))


@pytest.mark.parametrize("recorte", [[0.5, 0.5, 0.4, 0.9], [0, 0, 1.2, 1], [0, 0, 0.1, 0.1], [0, 0, 1]])
def test_recorte_invalido(ecg, recorte):
    with pytest.raises(ErroImagem):
        aplicar_ajustes(ecg, 0, recorte)


def test_rotacao_invalida(ecg):
    with pytest.raises(ErroImagem):
        aplicar_ajustes(ecg, 45)


def test_png_e_jpeg_aceitos(ecg):
    assert carregar_imagem(it.para_bytes(ecg, "PNG")).size == ecg.size
    assert carregar_imagem(it.para_bytes(ecg, "JPEG")).size == ecg.size


@pytest.mark.parametrize("conteudo,codigo", [
    (b"", "arquivo_vazio"),
    (b"isto nao e uma imagem", "arquivo_invalido"),
    (b"%PDF-1.4 falso", "arquivo_invalido"),
])
def test_arquivos_invalidos(conteudo, codigo):
    with pytest.raises(ErroImagem) as e:
        carregar_imagem(conteudo)
    assert e.value.codigo == codigo


def test_formato_nao_aceito(ecg):
    with pytest.raises(ErroImagem) as e:
        carregar_imagem(it.para_bytes(ecg, "GIF"))
    assert e.value.codigo == "formato_invalido"


def test_resolucao_baixa():
    with pytest.raises(ErroImagem) as e:
        carregar_imagem(it.para_bytes(Image.new("RGB", (300, 200), "white")))
    assert e.value.codigo == "resolucao_baixa"


def test_arquivo_grande_demais():
    with pytest.raises(ErroImagem) as e:
        carregar_imagem(b"0" * (config.MAX_BYTES + 1))
    assert e.value.codigo == "arquivo_grande"


# --- Imagens REAIS da base (pasta amostras/, fora do Git por causa da licença; o teste é pulado se não existir)
from pathlib import Path

AMOSTRAS = sorted((Path(__file__).resolve().parent.parent / "amostras").glob("*.jpg"))
precisa_amostras = pytest.mark.skipif(not AMOSTRAS, reason="pasta amostras/ ausente")


@precisa_amostras
@pytest.mark.parametrize("caminho", AMOSTRAS, ids=lambda p: p.name)
def test_imagem_real_aprovada_com_4_faixas(caminho):
    q = avaliar_qualidade(carregar_imagem(caminho.read_bytes()))
    assert q.aprovada, q.problemas
    assert q.medidas["faixas"] == 4
    x0, y0, x1, y1 = q.area_ecg                 # quadro rosa: o cabeçalho fica de fora
    assert y0 > 0.1 and x1 - x0 > 0.8


@precisa_amostras
@pytest.mark.parametrize("fracao", [1 / 3, 1 / 2])
def test_imagem_real_cortada_recusada(fracao):
    img = carregar_imagem(AMOSTRAS[0].read_bytes())
    cortada = img.crop((0, 0, img.width, round(img.height * fracao)))
    q = avaliar_qualidade(carregar_imagem(it.para_bytes(cortada, "JPEG")))
    assert not q.aprovada and "poucas_faixas" in codigos(q)


def test_pixels_demais():
    # PNG pequeno em bytes (uma cor só), mas com 36 megapixels: tem de ser recusado
    buf = io.BytesIO()
    Image.new("1", (6000, 6000), 1).save(buf, format="PNG")
    with pytest.raises(ErroImagem) as e:
        carregar_imagem(buf.getvalue())
    assert e.value.codigo == "pixels_demais"
