"use strict";
/*
 * Front-end em JavaScript puro. Toda análise é feita pela API real (/api/...).
 * Nenhum resultado é inventado aqui: a página só mostra o que a API devolve.
 * Todo texto vindo da API é inserido com textContent (nunca como HTML).
 */

const $ = (id) => document.getElementById(id);
const MAX_BYTES = 10 * 1024 * 1024;

// Layout 3×4 + tira de ritmo (D29: posições APROXIMADAS dentro da área do ECG)
const LAYOUT = [
  ["I", "aVR", "V1", "V4"],
  ["II", "aVL", "V2", "V5"],
  ["III", "aVF", "V3", "V6"],
];

const estado = {
  arquivo: null,
  rotacao: 0,
  recorte: null,          // [x0, y0, x1, y1] em frações da imagem girada
  modo: "previa",         // "previa" (imagem local girada) ou "analisada" (imagem devolvida pela API)
  analise: null,
  areaEcg: [0, 0, 1, 1],
  historico: [],
  urlPrevia: null,
  zoom: { s: 1, tx: 0, ty: 0 },
  modoRecorte: false,
};

// ------------------------------------------------------------------ utilidades

function el(tag, classe, texto) {
  const e = document.createElement(tag);
  if (classe) e.className = classe;
  if (texto !== undefined) e.textContent = texto;
  return e;
}

async function lerErro(resp) {
  try {
    const j = await resp.json();
    return j.detail && typeof j.detail === "string" ? j.detail : `Erro ${resp.status}`;
  } catch {
    return `Erro ${resp.status}`;
  }
}

function parametros() {
  const p = new URLSearchParams({ rotacao: String(estado.rotacao) });
  if (estado.recorte) p.set("recorte", estado.recorte.map((v) => v.toFixed(4)).join(","));
  return p.toString();
}

function pct(v) {
  return (v * 100).toFixed(1).replace(".", ",") + "%";
}

// ------------------------------------------------------------------ servidor

async function verificarServidor() {
  const alvo = $("estadoServidor");
  try {
    const r = await fetch("/api/saude");
    const j = await r.json();
    if (j.modelo_carregado) {
      alvo.textContent = "Servidor e modelo prontos";
      alvo.className = "estado ok";
    } else {
      alvo.textContent = "Modelo de IA não carregado: só o controle de qualidade funciona";
      alvo.className = "estado erro";
      alvo.title = j.erro_modelo || "";
    }
  } catch {
    alvo.textContent = "Servidor indisponível";
    alvo.className = "estado erro";
  }
}

async function carregarInfoModelo() {
  const alvo = $("infoModelo");
  try {
    const r = await fetch("/api/modelo");
    const j = await r.json();
    alvo.replaceChildren();
    if (!j.modelo_carregado) {
      alvo.append(el("p", "", "O modelo ainda não está na pasta models/ do servidor."));
    } else {
      alvo.append(el("p", "", `${j.descricao}. Entrada: ${j.entrada.largura} × ${j.entrada.altura} pixels.`));
      if (j.divisao) {
        const partes = Object.entries(j.divisao)
          .map(([p, c]) => `${{ treino: "treino", validacao: "validação", teste: "teste" }[p] || p}: ${Object.values(c).reduce((a, b) => a + b, 0)}`).join(" · ");
        alvo.append(el("p", "", `Imagens únicas por parte da divisão: ${partes}.`));
      }
    }
    const m = j.metricas_teste;
    if (!m) {
      alvo.append(el("p", "", "Métricas do conjunto de teste: ainda não disponíveis (arquivo resultado_teste.json ausente)."));
      return;
    }
    const valores = m.matriz_confusao ? m.matriz_confusao.valores : null;
    const acertos = valores ? valores.reduce((s, linha, i) => s + linha[i], 0) : null;
    const acuracia = acertos !== null ? `${pct(acertos / m.n_teste)} (${acertos} de ${m.n_teste})` : pct(m.acuracia);
    alvo.append(el("p", "", `Conjunto de teste: ${m.n_teste} imagens · acurácia ${acuracia} · F1 macro ${m.f1_macro.toFixed(3).replace(".", ",")}. ` +
      "O teste é pequeno: com poucas imagens por classe, os números variam muito."));
    const nomes = Object.fromEntries((j.classes || []).map((c) => [c.classe, c.nome]));
    const rolar = el("div", "tabela-rolar");
    const t = el("table", "tabela");
    const cab = el("tr");
    ["Classe", "Imagens (n)", "Precisão", "Sensibilidade", "IC 95% da sensibilidade"].forEach((h) => cab.append(el("th", "", h)));
    t.append(cab);
    for (const [c, v] of Object.entries(m.por_classe)) {
      const tr = el("tr");
      const ic = v.sensibilidade_IC95_wilson || [];
      const n2 = (x) => x.toFixed(2).replace(".", ",");
      [nomes[c] || c, String(v.n), n2(v.precisao), n2(v.sensibilidade),
        ic[0] != null ? `${n2(ic[0])} a ${n2(ic[1])}` : "—"].forEach((x) => tr.append(el("td", "", x)));
      t.append(tr);
    }
    rolar.append(t);
    alvo.append(rolar);
  } catch {
    alvo.textContent = "Não foi possível carregar as informações do modelo.";
  }
}

// ------------------------------------------------------------------ envio

function escolherArquivo(arquivo) {
  if (!arquivo) return;
  if (!["image/png", "image/jpeg"].includes(arquivo.type)) {
    alert("Envie uma imagem PNG ou JPEG.");
    return;
  }
  if (arquivo.size > MAX_BYTES) {
    alert("O arquivo passa de 10 MB.");
    return;
  }
  estado.arquivo = arquivo;
  estado.rotacao = 0;
  estado.recorte = null;
  estado.analise = null;
  estado.historico = [];
  $("nomeArquivo").textContent = `Arquivo: ${arquivo.name} (${(arquivo.size / 1024 / 1024).toFixed(2).replace(".", ",")} MB)`;
  $("secVisor").hidden = false;
  $("secResultado").hidden = true;
  $("secChat").hidden = true;
  $("mensagens").replaceChildren();
  $("btSugestao").hidden = true;
  mostrarPrevia();
  $("secVisor").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function mostrarPrevia() {
  estado.modo = "previa";
  $("imgMapa").hidden = true;
  $("grupoMapa").hidden = true;
  const img = await new Promise((ok, erro) => {
    const i = new Image();
    const url = URL.createObjectURL(estado.arquivo);
    i.onload = () => { URL.revokeObjectURL(url); ok(i); };
    i.onerror = () => { URL.revokeObjectURL(url); erro(); };
    i.src = url;
  }).catch(() => null);
  if (!img) {
    alert("Não foi possível abrir esta imagem no navegador.");
    return;
  }
  // Gira num canvas reduzido (no máximo 1600 px), só para a pré-visualização
  const escala = Math.min(1, 1600 / Math.max(img.width, img.height));
  const w = Math.round(img.width * escala), h = Math.round(img.height * escala);
  const girada = estado.rotacao % 180 !== 0;
  const c = document.createElement("canvas");
  c.width = girada ? h : w;
  c.height = girada ? w : h;
  const ctx = c.getContext("2d");
  ctx.translate(c.width / 2, c.height / 2);
  ctx.rotate((estado.rotacao * Math.PI) / 180);
  ctx.drawImage(img, -w / 2, -h / 2, w, h);
  const blob = await new Promise((ok) => c.toBlob(ok, "image/jpeg", 0.9));
  if (estado.urlPrevia) URL.revokeObjectURL(estado.urlPrevia);
  estado.urlPrevia = URL.createObjectURL(blob);
  await trocarImagem(estado.urlPrevia);
  estado.areaEcg = estado.recorte || [0, 0, 1, 1];
  desenharRecorte();
}

function trocarImagem(src) {
  return new Promise((ok) => {
    const base = $("imgBase");
    base.onload = () => { ajustar(); ok(); };
    base.src = src;
  });
}

// ------------------------------------------------------------------ zoom e navegação

function aplicarZoom() {
  const { s, tx, ty } = estado.zoom;
  $("palco").style.transform = `translate(${tx}px, ${ty}px) scale(${s})`;
}

function tamanhoImagem() {
  const b = $("imgBase");
  return { W: b.naturalWidth || 1, H: b.naturalHeight || 1 };
}

function focar(x0, y0, x1, y1, margem = 0.95) {
  const v = $("visor").getBoundingClientRect();
  const { W, H } = tamanhoImagem();
  const rw = (x1 - x0) * W, rh = (y1 - y0) * H;
  const s = Math.min(v.width / rw, v.height / rh) * margem;
  estado.zoom = {
    s,
    tx: v.width / 2 - ((x0 + x1) / 2) * W * s,
    ty: v.height / 2 - ((y0 + y1) / 2) * H * s,
  };
  aplicarZoom();
}

function ajustar() {
  focar(0, 0, 1, 1, 1);
}

function zoomEm(fator, cx, cy) {
  const z = estado.zoom;
  const novo = Math.min(Math.max(z.s * fator, 0.05), 12);
  const f = novo / z.s;
  estado.zoom = { s: novo, tx: cx - (cx - z.tx) * f, ty: cy - (cy - z.ty) * f };
  aplicarZoom();
}

function zoomCentro(fator) {
  const v = $("visor").getBoundingClientRect();
  zoomEm(fator, v.width / 2, v.height / 2);
}

function montarBotoesDerivacoes() {
  const alvo = $("botoesDerivacoes");
  LAYOUT.forEach((linha, i) => linha.forEach((nome, j) => {
    const b = el("button", "", nome);
    b.type = "button";
    b.addEventListener("click", () => irPara(i, j));
    alvo.append(b);
  }));
  const r = el("button", "", "Ritmo (II)");
  r.type = "button";
  r.addEventListener("click", () => irPara(3, null));
  alvo.append(r);
}

function irPara(linha, coluna) {
  const [ax0, ay0, ax1, ay1] = estado.modo === "analisada" ? estado.areaEcg : (estado.recorte || [0, 0, 1, 1]);
  const lh = (ay1 - ay0) / 4, cw = (ax1 - ax0) / 4;
  const y0 = ay0 + linha * lh;
  if (coluna === null) focar(ax0, y0, ax1, y0 + lh);
  else focar(ax0 + coluna * cw, y0, ax0 + (coluna + 1) * cw, y0 + lh);
}

function pontoNaImagem(evento) {
  const v = $("visor").getBoundingClientRect();
  const { W, H } = tamanhoImagem();
  const { s, tx, ty } = estado.zoom;
  const x = (evento.clientX - v.left - tx) / s / W;
  const y = (evento.clientY - v.top - ty) / s / H;
  return [Math.min(Math.max(x, 0), 1), Math.min(Math.max(y, 0), 1)];
}

function configurarVisor() {
  const visor = $("visor");
  let arrasto = null;

  visor.addEventListener("wheel", (e) => {
    e.preventDefault();
    const v = visor.getBoundingClientRect();
    zoomEm(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - v.left, e.clientY - v.top);
  }, { passive: false });

  visor.addEventListener("pointerdown", (e) => {
    visor.setPointerCapture(e.pointerId);
    if (estado.modoRecorte && estado.modo === "previa") {
      arrasto = { tipo: "recorte", inicio: pontoNaImagem(e) };
    } else {
      arrasto = { tipo: "mover", x: e.clientX, y: e.clientY, tx: estado.zoom.tx, ty: estado.zoom.ty };
      visor.classList.add("arrastando");
    }
  });
  visor.addEventListener("pointermove", (e) => {
    if (!arrasto) return;
    if (arrasto.tipo === "mover") {
      estado.zoom.tx = arrasto.tx + (e.clientX - arrasto.x);
      estado.zoom.ty = arrasto.ty + (e.clientY - arrasto.y);
      aplicarZoom();
    } else {
      const [x, y] = pontoNaImagem(e);
      const [x0, y0] = arrasto.inicio;
      arrasto.atual = [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)];
      desenharRecorte(arrasto.atual);
    }
  });
  const soltar = () => {
    if (arrasto && arrasto.tipo === "recorte" && arrasto.atual) {
      const [x0, y0, x1, y1] = arrasto.atual;
      if (x1 - x0 >= 0.2 && y1 - y0 >= 0.2) {
        definirRecorte(arrasto.atual);
      } else {
        alert("Recorte pequeno demais: ele precisa ter pelo menos 20% da largura e da altura.");
        desenharRecorte();
      }
      alternarModoRecorte(false);
    }
    arrasto = null;
    visor.classList.remove("arrastando");
  };
  visor.addEventListener("pointerup", soltar);
  visor.addEventListener("pointercancel", soltar);

  visor.addEventListener("keydown", (e) => {
    const passo = 40;
    const acoes = {
      "+": () => zoomCentro(1.2), "=": () => zoomCentro(1.2), "-": () => zoomCentro(1 / 1.2), "0": ajustar,
      ArrowLeft: () => { estado.zoom.tx += passo; aplicarZoom(); },
      ArrowRight: () => { estado.zoom.tx -= passo; aplicarZoom(); },
      ArrowUp: () => { estado.zoom.ty += passo; aplicarZoom(); },
      ArrowDown: () => { estado.zoom.ty -= passo; aplicarZoom(); },
    };
    if (acoes[e.key]) { e.preventDefault(); acoes[e.key](); }
  });
  window.addEventListener("resize", () => { if ($("imgBase").src) ajustar(); });
}

// ------------------------------------------------------------------ rotação e recorte

function girar(graus) {
  estado.rotacao = (estado.rotacao + graus + 360) % 360;
  estado.recorte = null;     // o recorte antigo não vale para a imagem girada
  $("btSugestao").hidden = true;
  atualizarInfoRecorte();
  mostrarPrevia();
}

function alternarModoRecorte(ligar) {
  estado.modoRecorte = ligar;
  $("btRecortar").setAttribute("aria-pressed", String(ligar));
  $("visor").classList.toggle("modo-recorte", ligar);
  if (ligar && estado.modo !== "previa") mostrarPrevia();
}

function definirRecorte(r) {
  estado.recorte = r;
  atualizarInfoRecorte();
  if (estado.modo !== "previa") mostrarPrevia();
  else desenharRecorte();
}

function desenharRecorte(r = estado.recorte) {
  const caixa = $("caixaRecorte");
  if (!r || estado.modo !== "previa") { caixa.hidden = true; return; }
  const [x0, y0, x1, y1] = r;
  Object.assign(caixa.style, {
    left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`,
  });
  caixa.hidden = false;
}

function atualizarInfoRecorte() {
  $("infoRecorte").textContent = estado.recorte ? "recorte definido (será aplicado na análise)" : "sem recorte";
  $("btSemRecorte").hidden = !estado.recorte;
}

// ------------------------------------------------------------------ análise

async function analisar() {
  if (!estado.arquivo) return;
  $("btAnalisar").disabled = true;
  $("carregando").hidden = false;
  try {
    const r = await fetch(`/api/analisar?${parametros()}`, {
      method: "POST", body: estado.arquivo, headers: { "Content-Type": estado.arquivo.type },
    });
    if (!r.ok) {
      mostrarErro(await lerErro(r));
      return;
    }
    const j = await r.json();
    estado.analise = j;
    estado.historico = [];
    $("mensagens").replaceChildren();
    await mostrarResultado(j);
  } catch {
    mostrarErro("Não foi possível falar com o servidor.");
  } finally {
    $("btAnalisar").disabled = false;
    $("carregando").hidden = true;
  }
}

function mostrarErro(msg) {
  $("secResultado").hidden = false;
  $("blocoClassificacao").hidden = true;
  $("secChat").hidden = true;
  $("btPdf").hidden = true;
  const q = $("blocoQualidade");
  q.replaceChildren();
  const caixa = el("div", "qualidade ruim");
  caixa.append(el("p", "", "A imagem não pôde ser analisada: " + msg));
  q.append(caixa);
}

async function mostrarResultado(j) {
  $("secResultado").hidden = false;
  $("btPdf").hidden = false;

  // Imagem que o servidor de fato analisou (já girada/recortada) + mapa de calor
  estado.modo = "analisada";
  $("caixaRecorte").hidden = true;
  await trocarImagem("data:image/jpeg;base64," + j.imagem_jpeg);
  estado.areaEcg = j.qualidade.area_ecg;
  if (j.mapa_calor_png) {
    $("imgMapa").src = "data:image/png;base64," + j.mapa_calor_png;
    $("imgMapa").hidden = !$("chkMapa").checked;
    $("grupoMapa").hidden = false;
    atualizarOpacidade();
  } else {
    $("imgMapa").hidden = true;
    $("grupoMapa").hidden = true;
  }

  // Sugestão de recorte (só faz sentido se a análise foi feita sem recorte)
  const sug = j.qualidade.sugestao_recorte;
  $("btSugestao").hidden = !(sug && !estado.recorte);
  $("btSugestao").onclick = () => definirRecorte(sug);

  // Qualidade
  const q = $("blocoQualidade");
  q.replaceChildren();
  const caixa = el("div", "qualidade " + (j.qualidade.aprovada ? "ok" : "ruim"));
  caixa.append(el("p", "", j.qualidade.aprovada
    ? "✔ Imagem aprovada no controle de qualidade."
    : "✖ Imagem recusada no controle de qualidade. Ela NÃO foi classificada:"));
  if (j.qualidade.problemas.length) {
    const ul = el("ul");
    j.qualidade.problemas.forEach((p) => ul.append(el("li", "", p.mensagem)));
    caixa.append(ul);
  }
  q.append(caixa);
  if (j.qualidade.avisos.length) {
    const av = el("div", "alerta");
    av.append(el("p", "", "Avisos:"));
    const ul = el("ul");
    j.qualidade.avisos.forEach((a) => ul.append(el("li", "", a.mensagem)));
    av.append(ul);
    q.append(av);
  }
  if (j.qualidade.aprovada && !j.modelo_disponivel) {
    q.append(el("div", "alerta", "O modelo de IA não está carregado no servidor, por isso a imagem não foi classificada. " + (j.erro_modelo || "")));
  }

  // Classificação
  const res = j.resultado;
  $("blocoClassificacao").hidden = !res;
  $("secChat").hidden = !res;
  if (res) {
    $("classePrevista").textContent = res.nome;
    $("pontuacaoPrevista").textContent = `Pontuação do modelo: ${pct(res.pontuacao)}`;
    $("avisoInfarto").hidden = !res.aviso_infarto;
    $("avisoInfarto").textContent = res.aviso_infarto || "";
    $("avisoConfianca").hidden = !res.aviso_confianca;
    $("avisoConfianca").textContent = res.aviso_confianca || "";
    const barras = $("barras");
    barras.replaceChildren();
    res.pontuacoes.forEach((p) => {
      const linha = el("div", "barra-linha" + (p.classe === res.classe ? " prevista" : ""));
      linha.append(el("span", "", p.nome));
      const fundo = el("div", "barra-fundo");
      fundo.setAttribute("role", "img");
      fundo.setAttribute("aria-label", `${p.nome}: ${pct(p.pontuacao)}`);
      const cheia = el("div", "barra-cheia");
      cheia.style.width = `${Math.max(p.pontuacao * 100, 0.5)}%`;
      fundo.append(cheia);
      linha.append(fundo, el("span", "barra-valor", pct(p.pontuacao)));
      barras.append(linha);
    });
    $("notaPontuacao").textContent = j.avisos_fixos.pontuacao;
    $("explicacao").textContent = res.explicacao;
    $("notaMapa").textContent = j.avisos_fixos.mapa + " Use o controle \"Mapa de calor\" acima da imagem para ligar, desligar ou ajustar a intensidade.";
  }
  const lim = $("listaLimitacoes");
  lim.replaceChildren();
  j.limitacoes.forEach((l) => lim.append(el("li", "", l)));
  $("secResultado").scrollIntoView({ behavior: "smooth", block: "start" });
}

function atualizarOpacidade() {
  $("imgMapa").style.opacity = String(Number($("opacidade").value) / 100);
}

// ------------------------------------------------------------------ PDF

async function baixarPdf() {
  if (!estado.arquivo) return;
  $("btPdf").disabled = true;
  $("carregandoPdf").hidden = false;
  try {
    const r = await fetch(`/api/relatorio?${parametros()}`, {
      method: "POST", body: estado.arquivo, headers: { "Content-Type": estado.arquivo.type },
    });
    if (!r.ok) { alert(await lerErro(r)); return; }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const nome = (r.headers.get("Content-Disposition") || "").match(/filename="([^"]+)"/);
    a.href = url;
    a.download = nome ? nome[1] : "relatorio_ecg.pdf";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch {
    alert("Não foi possível gerar o PDF.");
  } finally {
    $("btPdf").disabled = false;
    $("carregandoPdf").hidden = true;
  }
}

// ------------------------------------------------------------------ chatbot

function adicionarMensagem(papel, texto) {
  // O Gemini às vezes marca negrito com **asteriscos**: tira os asteriscos (o texto continua sendo só texto)
  if (papel === "assistente") texto = texto.replace(/\*\*(.+?)\*\*/g, "$1").replace(/^\s*[*-]\s+/gm, "• ");
  const m = el("div", "msg " + papel, texto);
  $("mensagens").append(m);
  $("mensagens").scrollTop = $("mensagens").scrollHeight;
  return m;
}

async function enviarPergunta(pergunta) {
  pergunta = pergunta.trim();
  if (!pergunta || !estado.analise) return;
  $("pergunta").value = "";
  $("btEnviar").disabled = true;
  adicionarMensagem("usuario", pergunta);
  const espera = adicionarMensagem("assistente", "Pensando…");
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contexto: estado.analise.contexto_chat,
        pergunta,
        historico: estado.historico.slice(-6),
      }),
    });
    espera.remove();
    if (!r.ok) {
      adicionarMensagem("erro", await lerErro(r));
      return;
    }
    const j = await r.json();
    adicionarMensagem("assistente", j.resposta);
    estado.historico.push({ papel: "usuario", texto: pergunta }, { papel: "assistente", texto: j.resposta });
  } catch {
    espera.remove();
    adicionarMensagem("erro", "Não foi possível falar com o servidor.");
  } finally {
    $("btEnviar").disabled = false;
    $("pergunta").focus();
  }
}

// ------------------------------------------------------------------ início

function iniciar() {
  const entrada = $("arquivo");
  const area = $("areaSoltar");
  entrada.addEventListener("change", () => escolherArquivo(entrada.files[0]));
  ["dragenter", "dragover"].forEach((t) => area.addEventListener(t, (e) => { e.preventDefault(); area.classList.add("ativo"); }));
  ["dragleave", "drop"].forEach((t) => area.addEventListener(t, (e) => { e.preventDefault(); area.classList.remove("ativo"); }));
  area.addEventListener("drop", (e) => escolherArquivo(e.dataTransfer.files[0]));

  $("btGirarEsq").addEventListener("click", () => girar(-90));
  $("btGirarDir").addEventListener("click", () => girar(90));
  $("btRecortar").addEventListener("click", () => alternarModoRecorte(!estado.modoRecorte));
  $("btSemRecorte").addEventListener("click", () => definirRecorte(null));
  $("btMais").addEventListener("click", () => zoomCentro(1.25));
  $("btMenos").addEventListener("click", () => zoomCentro(1 / 1.25));
  $("btAjustar").addEventListener("click", ajustar);
  $("chkMapa").addEventListener("change", () => { $("imgMapa").hidden = !$("chkMapa").checked; });
  $("opacidade").addEventListener("input", atualizarOpacidade);
  $("btAnalisar").addEventListener("click", analisar);
  $("btPdf").addEventListener("click", baixarPdf);
  $("formChat").addEventListener("submit", (e) => { e.preventDefault(); enviarPergunta($("pergunta").value); });
  $("sugestoes").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => enviarPergunta(b.textContent)));

  montarBotoesDerivacoes();
  configurarVisor();
  verificarServidor();
  carregarInfoModelo();
}

document.addEventListener("DOMContentLoaded", iniciar);
