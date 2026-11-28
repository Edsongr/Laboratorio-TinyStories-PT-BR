#!/usr/bin/env python3
"""Relatório HTML do estudo, com gráficos (abre no navegador; Ctrl+P exporta PDF).

Junta o que não depende das notas do avaliador:
  - perda de validação do pré-treino e do SFT, por tamanho de modelo
  - curvas de treino
  - perda por faixa etária (testes/perda_faixa_<nome>/perda_faixa.json)
  - métricas automáticas da bateria de testes (aderência, repetição...), com o
    texto de referência (gerador) como teto
  - exemplos de pedido e resposta

Os exemplos nunca usam textos da amostra de avaliação humana (avaliacao_humana/
chave.json), para não revelar qual modelo escreveu um texto que ainda será avaliado.
As notas do avaliador LLM não entram aqui por enquanto (avaliação cega).

Uso:
  python treino/11_relatorio.py
  python treino/11_relatorio.py --bateria testes/sft_limpo_final --perda-faixa testes/perda_faixa_pretreino

Saída: relatorio/relatorio.html e relatorio/exemplos.md
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "dataset_lab" / "data" / "treino" / "sft_limpo" / "eval.jsonl"
PUBLICOS = ["3 a 5", "6 a 8", "9 a 11", "12 a 14"]
TIPOS = {"historia": "história", "fato_historico": "texto sobre história"}


def carregar_mod(arquivo: str):
    sys.path.insert(0, str(ROOT / "treino"))
    spec = importlib.util.spec_from_file_location(Path(arquivo).stem.replace("_", ""), ROOT / "treino" / arquivo)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def carregar_checar():
    """Reaproveita checar() do 08_testes.py (mesma métrica para modelos e referência)."""
    return carregar_mod("08_testes.py").checar


CRIT6 = ["gramatica", "coerencia", "criatividade", "segue_pedido", "final_pedido", "adequacao_publico"]
NOME_CRIT = {"gramatica": "gramática", "coerencia": "coerência", "criatividade": "criatividade",
             "segue_pedido": "segue o pedido", "final_pedido": "final pedido",
             "adequacao_publico": "adequação ao público", "fatos": "fatos (história)"}


def num(v: float, casas: int = 2) -> str:
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v: float, casas: int = 0) -> str:
    return num(100 * v, casas) + "%"


def esc(s) -> str:
    return html.escape(str(s))


def tamanho(nome: str) -> int:
    m = re.search(r"(\d+)M", nome)
    return int(m.group(1)) if m else 10 ** 6


# --------------------------------------------------------------------------- dados

def ler_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dados_treino() -> list[dict]:
    out = []
    for d in sorted((ROOT / "runs").glob("estudo3ep_*M"), key=lambda p: tamanho(p.name)):
        run = json.loads((d / "run.json").read_text())
        log = ler_jsonl(d / "log.jsonl")
        nome = run["config"]["name"]
        sft_dir = ROOT / "runs" / f"sft_limpo_estudo3ep_{nome}_30k"
        sft = ler_jsonl(sft_dir / "log.jsonl") if (sft_dir / "log.jsonl").exists() else []
        out.append({
            "nome": nome, "params": run["params_total"], "cfg": run["config"],
            "tokens": run["total_steps"] * run["tokens_por_passo"], "epocas": run["epochs"],
            "curva": [(l["tokens"], l["val"]["gerados"]) for l in log if "val" in l],
            "val": log[-1]["val"],
            "sft": sft[-1]["eval_loss"] if sft and "eval_loss" in sft[-1] else None,
            "sft_curva": [(l["step"], l["eval_loss"]) for l in sft if "eval_loss" in l],
        })
    return out


def dados_bateria(pasta: Path, checar) -> dict:
    por_exec = {}
    for p in sorted(pasta.glob("*.jsonl"), key=lambda p: tamanho(p.stem)):
        if p.name.startswith("notas_"):
            continue
        por_exec[p.stem] = ler_jsonl(p)
    # referência: o texto do gerador para o mesmo pedido, com as mesmas métricas
    refs = {}
    for l in open(EVAL, encoding="utf-8"):
        r = json.loads(l)
        refs[r["id"]] = r["text"]
    linhas0 = next(iter(por_exec.values()))
    casos = {}
    for l in linhas0:
        casos.setdefault(l["caso"], l)
    ref = []
    for c, l in sorted(casos.items()):
        if l["id"] in refs:
            ref.append({"caso": c, "amostra": 0, "publico": l["publico"], "type": l["type"], "prompt": l["prompt"],
                        "texto": refs[l["id"]], "terminou": True, **checar(refs[l["id"]], l["prompt"])})
    return {"execucoes": por_exec, "referencia": ref}


def media(linhas, k, filtro=lambda l: True):
    v = [float(l[k]) for l in linhas if l.get(k) is not None and filtro(l)]
    return sum(v) / len(v) if v else None


def chaves_humanas(pasta: Path) -> set[str]:
    p = pasta / "avaliacao_humana" / "chave.json"
    return set(json.loads(p.read_text()).values()) if p.exists() else set()


# --------------------------------------------------------------------------- gráficos (SVG)

W, H = 720, 320
ML, MR, MT, MB = 58, 132, 18, 46


def grafico_linhas(series, *, xlog=False, xticks=None, yticks=None, ydom=None, yfmt=lambda v: num(v, 1),
                   xtitulo="", ytitulo="", refs=(), rotulos_fim=True, marcadores=True, aria="") -> str:
    """series: [{"nome", "cor" (var CSS), "pontos": [(x, y, dica)]}]"""
    xs = [p[0] for s in series for p in s["pontos"]]
    ys = [p[1] for s in series for p in s["pontos"]] + [r[0] for r in refs]
    x0, x1 = min(xs), max(xs)
    if xlog:
        x0, x1 = math.log10(x0) - 0.06, math.log10(x1) + 0.06
    y0, y1 = ydom or (min(ys), max(ys))
    pw, ph = W - ML - MR, H - MT - MB
    fx = (lambda x: ML + (math.log10(x) - x0) / (x1 - x0) * pw) if xlog else (lambda x: ML + (x - x0) / (x1 - x0) * pw)
    fy = lambda y: MT + (1 - (y - y0) / (y1 - y0)) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}" class="grafico">']
    for t in yticks or []:
        o.append(f'<line x1="{ML}" x2="{ML + pw}" y1="{fy(t):.1f}" y2="{fy(t):.1f}" class="grade"/>'
                 f'<text x="{ML - 8}" y="{fy(t) + 4:.1f}" class="tick" text-anchor="end">{yfmt(t)}</text>')
    o.append(f'<line x1="{ML}" x2="{ML + pw}" y1="{MT + ph}" y2="{MT + ph}" class="eixo"/>')
    for v, rot in xticks or []:
        o.append(f'<text x="{fx(v):.1f}" y="{MT + ph + 18}" class="tick" text-anchor="middle">{esc(rot)}</text>')
    if xtitulo:
        o.append(f'<text x="{ML + pw / 2}" y="{H - 6}" class="titulo-eixo" text-anchor="middle">{esc(xtitulo)}</text>')
    if ytitulo:
        o.append(f'<text x="14" y="{MT + ph / 2}" class="titulo-eixo" text-anchor="middle" '
                 f'transform="rotate(-90 14 {MT + ph / 2})">{esc(ytitulo)}</text>')
    for yv, rot in refs:
        o.append(f'<line x1="{ML}" x2="{ML + pw}" y1="{fy(yv):.1f}" y2="{fy(yv):.1f}" class="ref"/>'
                 f'<text x="{ML + pw + 8}" y="{fy(yv) + 4:.1f}" class="rotulo">{esc(rot)}</text>')
    fins = []
    for s in series:
        pts = s["pontos"]
        d = " ".join(f"{'M' if i == 0 else 'L'}{fx(x):.1f},{fy(y):.1f}" for i, (x, y, _) in enumerate(pts))
        o.append(f'<path d="{d}" class="linha" style="stroke:var({s["cor"]})"/>')
        for x, y, dica in pts:
            if marcadores:
                o.append(f'<circle cx="{fx(x):.1f}" cy="{fy(y):.1f}" r="4.5" class="ponto" style="fill:var({s["cor"]})"/>')
            o.append(f'<circle cx="{fx(x):.1f}" cy="{fy(y):.1f}" r="11" class="alvo" data-dica="{esc(dica)}"/>')
        fins.append([fy(pts[-1][1]), s["nome"], fx(pts[-1][0])])
    if rotulos_fim:
        fins.sort()
        for i in range(1, len(fins)):          # afasta rótulos que se sobrepõem, com linha-guia
            fins[i][0] = max(fins[i][0], fins[i - 1][0] + 15)
        for (yl, nome, xl), s in zip(fins, sorted(series, key=lambda s: fy(s["pontos"][-1][1]))):
            yreal = fy(s["pontos"][-1][1])
            if abs(yl - yreal) > 2:
                o.append(f'<line x1="{xl + 6:.1f}" y1="{yreal:.1f}" x2="{xl + 14:.1f}" y2="{yl - 4:.1f}" class="guia"/>')
            o.append(f'<text x="{xl + 16:.1f}" y="{yl:.1f}" class="rotulo">{esc(nome)}</text>')
    o.append("</svg>")
    return "".join(o)


def legenda(series) -> str:
    return '<div class="legenda">' + "".join(
        f'<span><i style="background:var({s["cor"]})"></i>{esc(s["nome"])}</span>' for s in series) + "</div>"


def tabela(cab, linhas, classe="") -> str:
    o = [f'<table class="{classe}"><thead><tr>' + "".join(f"<th>{esc(c)}</th>" for c in cab) + "</tr></thead><tbody>"]
    for l in linhas:
        o.append("<tr>" + "".join(f"<td>{c}</td>" for c in l) + "</tr>")
    return "".join(o) + "</tbody></table>"


def figura(titulo, sub, svg, tab, leg="", nota="") -> str:
    return (f'<figure><figcaption><h3>{esc(titulo)}</h3><p class="sub">{sub}</p></figcaption>{leg}{svg}'
            f'{f"<p class=nota>{nota}</p>" if nota else ""}'
            f'<details><summary>Ver tabela</summary>{tab}</details></figure>')


def ticks(a, b, passo):
    v, out = math.floor(a / passo) * passo, []
    while v <= b + 1e-9:
        if v >= a - 1e-9:
            out.append(round(v, 6))
        v += passo
    return out


# --------------------------------------------------------------------------- relatório

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bateria", default="testes/sft_limpo_final")
    ap.add_argument("--perda-faixa", default="testes/perda_faixa_pretreino")
    ap.add_argument("--saida", default="relatorio")
    ap.add_argument("--modelos-exemplo", default="1M,7M,33M", help="Modelos mostrados nos exemplos do HTML")
    args = ap.parse_args()

    pasta_bat = ROOT / args.bateria
    saida = ROOT / args.saida
    saida.mkdir(parents=True, exist_ok=True)
    checar = carregar_checar()
    tr = dados_treino()
    bat = dados_bateria(pasta_bat, checar)
    pf = json.loads((ROOT / args.perda_faixa / "perda_faixa.json").read_text())
    pf_res = sorted(pf["resultados"], key=lambda r: r["params"])
    humanas = chaves_humanas(pasta_bat)
    params = {t["nome"]: t["params"] for t in tr}
    xt = [(t["params"], t["nome"]) for t in tr]
    figs = []

    # 1. perda final x tamanho
    s_pre = {"nome": "pré-treino", "cor": "--s1",
             "pontos": [(t["params"], t["val"]["gerados"], f"{t['nome']} · pré-treino: {num(t['val']['gerados'], 3)}")
                        for t in tr]}
    s_sft = {"nome": "após SFT", "cor": "--s2",
             "pontos": [(t["params"], t["sft"], f"{t['nome']} · após SFT: {num(t['sft'], 3)}") for t in tr if t["sft"]]}
    ys = [p[1] for p in s_pre["pontos"] + s_sft["pontos"]]
    yd = (math.floor(min(ys) * 4) / 4, math.ceil(max(ys) * 4) / 4)
    tab = tabela(["modelo", "parâmetros", "tokens vistos", "tokens / parâmetro", "perda pré-treino", "perplexidade",
                  "perda após SFT"],
                 [[t["nome"], num(t["params"] / 1e6, 1) + " M", num(t["tokens"] / 1e9, 2) + " bi",
                   num(t["tokens"] / t["params"], 0), num(t["val"]["gerados"], 3), num(math.exp(t["val"]["gerados"]), 1),
                   num(t["sft"], 3) if t["sft"] else "-"] for t in tr], "num")
    figs.append(("treino", figura(
        "Perda de validação por tamanho de modelo",
        "Entropia cruzada por token em textos nunca vistos no treino; menor é melhor. Eixo horizontal em escala log.",
        grafico_linhas([s_pre, s_sft], xlog=True, xticks=xt, yticks=ticks(*yd, 0.25), ydom=yd,
                       yfmt=lambda v: num(v, 2), xtitulo="parâmetros", ytitulo="perda",
                       aria="Perda de validação cai com o tamanho do modelo, no pré-treino e após o SFT"),
        tab, legenda([s_pre, s_sft]),
        "Pré-treino: validação dos textos gerados. SFT: validação dos pares pedido-texto (só o texto conta na perda). "
        "As duas não são diretamente comparáveis entre si; o que importa é a tendência com o tamanho.")))

    # 2. curvas de treino
    cores7 = [f"--s{i}" for i in range(1, 8)]
    curvas = []
    for t, cor in zip(tr, cores7):
        pts = [(tk / 1e9, v, f"{t['nome']} · {num(tk / 1e9, 2)} bi tokens: {num(v, 3)}") for tk, v in t["curva"]]
        curvas.append({"nome": t["nome"], "cor": cor, "pontos": pts})
    y_hi = 3.6
    for c in curvas:
        c["pontos"] = [p for p in c["pontos"] if p[1] <= y_hi]
    ymin = math.floor(min(p[1] for c in curvas for p in c["pontos"]) * 4) / 4
    tab = tabela(["modelo"] + [f"{f} época{'s' if f > 1 else ''}" for f in (1, 2, 3)],
                 [[t["nome"]] + [num(min(t["curva"], key=lambda c: abs(c[0] - t["tokens"] * f / 3))[1], 3)
                                 for f in (1, 2, 3)] for t in tr], "num")
    figs.append(("treino", figura(
        "Curvas de validação durante o pré-treino",
        f"Perda nos textos gerados de validação a cada 500 passos; 3 épocas, {num(tr[0]['tokens'] / 1e9, 2)} bi tokens "
        f"por modelo. Pontos acima de {num(y_hi, 1)} (início do treino) foram omitidos.",
        grafico_linhas(curvas, xticks=[(v, num(v, 1)) for v in ticks(0, tr[0]["tokens"] / 1e9, 0.5)],
                       yticks=ticks(ymin, y_hi, 0.25), ydom=(ymin, y_hi), yfmt=lambda v: num(v, 2),
                       xtitulo="tokens vistos (bilhões)", ytitulo="perda", marcadores=False,
                       aria="Curvas de perda de validação dos sete modelos ao longo do treino"),
        tab, legenda(curvas), "A perda segue caindo até o fim nas 3 épocas, sem sinal de sobreajuste.")))

    # 3. perda por faixa etária
    cores_faixa = ["--o1", "--o2", "--o3", "--o4"]
    s_faixa = []
    for f, cor in zip(PUBLICOS, cores_faixa):
        k = f"gerados {f}"
        s_faixa.append({"nome": f"{f} anos", "cor": cor, "pontos": [
            (r["params"], r["perda"][k], f"{r['modelo']} · {f} anos: {num(r['perda'][k], 3)}") for r in pf_res]})
    ys = [p[1] for s in s_faixa for p in s["pontos"]]
    yd = (math.floor(min(ys) * 4) / 4, math.ceil(max(ys) * 4) / 4)
    nd = pf["n_docs"]
    tab = tabela(["modelo"] + [f"{f} anos" for f in PUBLICOS] + ["TinyStories (3-4)", "Historinhas (~5-10)"],
                 [[r["modelo"]] + [num(r["perda"][f"gerados {f}"], 3) for f in PUBLICOS] +
                  [num(r["perda"]["tinystories (3-4)"], 3), num(r["perda"]["historinhas (~5-10)"], 3)] for r in pf_res] +
                 [["documentos"] + [num(nd[f"gerados {f}"], 0) for f in PUBLICOS] +
                  [num(nd["tinystories (3-4)"], 0), num(nd["historinhas (~5-10)"], 0)]], "num")
    figs.append(("faixa", figura(
        "Perda de validação por faixa etária pedida",
        "Modelos de pré-treino, textos gerados de validação separados pelo público para o qual foram escritos.",
        grafico_linhas(s_faixa, xlog=True, xticks=xt, yticks=ticks(*yd, 0.25), ydom=yd, yfmt=lambda v: num(v, 2),
                       xtitulo="parâmetros", ytitulo="perda",
                       aria="Perda por faixa etária: textos para crianças mais velhas têm perda maior"),
        tab, legenda(s_faixa),
        "Comparar faixas mistura idade e estilo (textos para mais velhos são mais longos e variados). "
        "O dado mais informativo é como a distância entre as faixas muda com o tamanho.")))

    base = pf_res[0]
    gap = [{"nome": "12-14 menos 3-5", "cor": "--s1", "pontos": [
        (r["params"], r["perda"]["gerados 12 a 14"] - r["perda"]["gerados 3 a 5"],
         f"{r['modelo']} · diferença: {num(r['perda']['gerados 12 a 14'] - r['perda']['gerados 3 a 5'], 3)}")
        for r in pf_res]}]
    ganho = lambda r, k: 1 - r["perda"][k] / base["perda"][k]
    tab = tabela(["modelo", "12-14 menos 3-5"] + [f"ganho {f}" for f in PUBLICOS],
                 [[r["modelo"], num(r["perda"]["gerados 12 a 14"] - r["perda"]["gerados 3 a 5"], 3)] +
                  [pct(ganho(r, f"gerados {f}"), 1) for f in PUBLICOS] for r in pf_res], "num")
    gmax = max(p[1] for p in gap[0]["pontos"])
    figs.append(("faixa", figura(
        "Distância entre a faixa mais velha e a mais nova",
        "Perda em 12-14 anos menos perda em 3-5 anos. Quanto menor, mais o modelo domina os textos mais exigentes "
        "em relação aos mais simples.",
        grafico_linhas(gap, xlog=True, xticks=xt, yticks=ticks(0, gmax + 0.1, 0.1), ydom=(0, math.ceil(gmax * 10) / 10),
                       yfmt=lambda v: num(v, 1), xtitulo="parâmetros", ytitulo="diferença de perda",
                       rotulos_fim=False, aria="A diferença entre faixas diminui com o tamanho"),
        tab, "", f"Na tabela, \"ganho\" é a redução da perda em relação ao modelo de {base['modelo']}.")))

    # 4. bateria: métricas automáticas
    ex = bat["execucoes"]
    ref = bat["referencia"]
    nome_exec = {e: ls[0]["modelo"] for e, ls in ex.items()}
    met = {e: {k: media(ls, k) for k in ("palavras", "personagens", "terminou", "rep3", "palavras_txt")}
           for e, ls in ex.items()}
    met_ref = {k: media(ref, k) for k in ("palavras", "personagens", "rep3", "palavras_txt")}
    s_pal = [{"nome": "palavras pedidas", "cor": "--s1", "pontos": [
        (params[nome_exec[e]], met[e]["palavras"], f"{nome_exec[e]} · palavras pedidas: {pct(met[e]['palavras'])}")
        for e in ex]},
        {"nome": "personagens", "cor": "--s2", "pontos": [
            (params[nome_exec[e]], met[e]["personagens"], f"{nome_exec[e]} · personagens: {pct(met[e]['personagens'])}")
            for e in ex]}]
    n_txt = len(next(iter(ex.values())))
    n_casos = len({l["caso"] for l in next(iter(ex.values()))})
    tab = tabela(["modelo", "palavras pedidas", "personagens", "terminou", "repetição (rep3)", "palavras por texto",
                  "traço duplo"],
                 [[nome_exec[e], pct(met[e]["palavras"]), pct(met[e]["personagens"]), pct(met[e]["terminou"]),
                   pct(met[e]["rep3"], 1), num(met[e]["palavras_txt"], 0),
                   f"{sum(l['traco_duplo'] for l in ex[e])}/{len(ex[e])}"] for e in ex] +
                 [["<b>referência</b>", pct(met_ref["palavras"]), pct(met_ref["personagens"]), "-",
                   pct(met_ref["rep3"], 1), num(met_ref["palavras_txt"], 0), "-"]], "num")
    figs.append(("bateria", figura(
        "Aderência ao pedido",
        f"% das palavras e dos personagens pedidos que aparecem no texto. {n_casos} pedidos × "
        f"{n_txt // n_casos} amostras por modelo.",
        grafico_linhas(s_pal, xlog=True, xticks=xt, yticks=ticks(0, 1, 0.2), ydom=(0, 1), yfmt=lambda v: pct(v),
                       xtitulo="parâmetros", ytitulo="% atendido",
                       refs=([(met_ref["palavras"], f"referência {pct(met_ref['palavras'])}")]
                             if abs(met_ref["personagens"] - met_ref["palavras"]) <= 0.02 else
                             [(met_ref["palavras"], f"ref. palavras {pct(met_ref['palavras'])}"),
                              (met_ref["personagens"], f"ref. personag. {pct(met_ref['personagens'])}")]),
                       aria="Aderência às palavras pedidas sobe até 7M e depois estabiliza"),
        tab, legenda(s_pal),
        "Linha tracejada: o texto de referência (escrito pelo gerador para o mesmo pedido), medido do mesmo jeito. "
        "A métrica aceita flexões simples (\"sair\" → \"saiu\"), mas não sinônimos.")))

    s_pub = []
    for f, cor in zip(PUBLICOS, cores_faixa):
        pts = []
        for e in ex:
            v = media(ex[e], "palavras", lambda l: f in (l["publico"] or ""))
            pts.append((params[nome_exec[e]], v, f"{nome_exec[e]} · {f} anos: {pct(v)}"))
        s_pub.append({"nome": f"{f} anos", "cor": cor, "pontos": pts})
    tab = tabela(["modelo"] + [f"{f} anos" for f in PUBLICOS],
                 [[nome_exec[e]] + [pct(media(ex[e], "palavras", lambda l, f=f: f in (l["publico"] or "")))
                                    for f in PUBLICOS] for e in ex] +
                 [["<b>referência</b>"] + [pct(media(ref, "palavras", lambda l, f=f: f in (l["publico"] or "")))
                                           for f in PUBLICOS]], "num")
    figs.append(("bateria", figura(
        "Palavras pedidas, por público",
        "% das palavras pedidas que aparecem no texto, separado pela faixa etária do pedido.",
        grafico_linhas(s_pub, xlog=True, xticks=xt, yticks=ticks(0, 0.6, 0.1), ydom=(0, 0.6), yfmt=lambda v: pct(v),
                       xtitulo="parâmetros", ytitulo="% das palavras",
                       aria="Aderência às palavras por faixa etária do pedido"),
        tab, legenda(s_pub),
        f"Cada ponto tem só {n_txt // 7} a {n_txt // 4} textos; diferenças de poucos pontos entre faixas são ruído.")))

    s_rep = [{"nome": "repetição", "cor": "--s1", "pontos": [
        (params[nome_exec[e]], met[e]["rep3"], f"{nome_exec[e]} · trigramas repetidos: {pct(met[e]['rep3'], 1)}")
        for e in ex]}]
    rmax = max(p[1] for p in s_rep[0]["pontos"])
    figs.append(("bateria", figura(
        "Repetição",
        "% de sequências de 3 palavras que se repetem no mesmo texto (indica laços e frases repetidas).",
        grafico_linhas(s_rep, xlog=True, xticks=xt, yticks=ticks(0, rmax + 0.005, 0.01),
                       ydom=(0, math.ceil(rmax * 100) / 100), yfmt=lambda v: pct(v), xtitulo="parâmetros",
                       ytitulo="trigramas repetidos", rotulos_fim=False,
                       refs=[(met_ref["rep3"], f"referência {pct(met_ref['rep3'], 1)}")],
                       aria="A repetição cai com o tamanho do modelo"),
        tabela(["modelo", "repetição"], [[nome_exec[e], pct(met[e]["rep3"], 1)] for e in ex] +
               [["<b>referência</b>", pct(met_ref["rep3"], 1)]], "num"))))

    # 5. exemplos (sem textos da amostra humana)
    mostrar = [m.strip() for m in args.modelos_exemplo.split(",")]
    exec_por_nome = {nome_exec[e]: e for e in ex}
    linhas0 = next(iter(ex.values()))
    grupos = defaultdict(list)
    for l in linhas0:
        if l["amostra"] == 0:
            pub = next((f for f in PUBLICOS if f in (l["publico"] or "")), "?")
            grupos[(l["type"], pub)].append(l["caso"])

    def texto_livre(e, caso):
        for l in ex[e]:
            if l["caso"] == caso and f"{e}|{caso}|{l['amostra']}" not in humanas:
                return l
        return None

    exemplos = []
    for (tipo, pub), casos in sorted(grupos.items(), key=lambda kv: (kv[0][0], PUBLICOS.index(kv[0][1]))):
        for c in casos:
            if f"referencia|{c}|0" in humanas:
                continue
            textos = {nome_exec[e]: texto_livre(e, c) for e in ex}
            if all(textos.values()):
                r = next(r for r in ref if r["caso"] == c)
                exemplos.append({"tipo": tipo, "publico": pub, "caso": c, "prompt": r["prompt"], "ref": r["texto"],
                                 "textos": textos})
                break

    def bloco_texto(t):
        return "".join(f"<p>{esc(p)}</p>" for p in t.split("\n") if p.strip())

    ex_html = []
    for x in exemplos:
        cols = [(m, x["textos"][m]) for m in mostrar if m in x["textos"]]
        corpo = "".join(
            f'<div class="col"><h4>{esc(m)} <span class="meta">amostra {l["amostra"] + 1} · '
            f'{pct(l.get("palavras", 0))} das palavras · {num(l["palavras_txt"], 0)} palavras'
            f'{"" if l["terminou"] else " · cortado"}</span></h4>{bloco_texto(l["texto"])}</div>' for m, l in cols)
        corpo += f'<div class="col ref"><h4>referência <span class="meta">texto do gerador</span></h4>{bloco_texto(x["ref"])}</div>'
        ex_html.append(f'<details class="exemplo"><summary><b>{esc(TIPOS.get(x["tipo"], x["tipo"]))}</b> · '
                       f'{esc(x["publico"])} anos</summary><pre class="pedido">{esc(x["prompt"])}</pre>'
                       f'<div class="colunas">{corpo}</div></details>')
    md = ["# Exemplos de pedido e resposta\n",
          f"Bateria `{args.bateria}`. Um pedido por grupo (tipo x público), primeira amostra que não está na "
          "amostra de avaliação humana. Temperatura 0,7, top-k 50.\n"]
    for x in exemplos:
        md.append(f"## {TIPOS.get(x['tipo'], x['tipo'])}, {x['publico']} anos (pedido {x['caso']})\n")
        md.append("```\n" + x["prompt"] + "\n```\n")
        for m in sorted(x["textos"], key=tamanho):
            l = x["textos"][m]
            md.append(f"### {m} (amostra {l['amostra'] + 1})\n\n{l['texto']}\n")
        md.append(f"### Referência (gerador)\n\n{x['ref']}\n")
    (saida / "exemplos.md").write_text("\n".join(md), encoding="utf-8")

    # 6. avaliação de qualidade (avaliador LLM + humano)
    qual_html, tile_q = "", None
    if (pasta_bat / "notas_llm.jsonl").exists():
        qual_html, tile_q = secao_qualidade(pasta_bat, params, xt)

    mem_html = secao_memorizacao(ROOT / "testes" / f"memorizacao_{pasta_bat.name}" / "memorizacao.json", params, xt)

    # 7. montagem
    t_last = tr[-1]
    tiles = [("modelos", f"{len(tr)}", f"de {num(tr[0]['params'] / 1e6, 1)} M a {num(t_last['params'] / 1e6, 1)} M parâmetros"),
             ("pré-treino", f"{num(tr[0]['tokens'] / 1e9, 1)} bi", f"tokens por modelo ({num(tr[0]['epocas'], 0)} épocas)"),
             ("perda de validação", f"{num(tr[0]['val']['gerados'], 2)} → {num(t_last['val']['gerados'], 2)}",
              f"{tr[0]['nome']} → {t_last['nome']}, textos gerados"),
             ("textos testados", num(n_txt * len(ex), 0), f"{n_casos} pedidos × {n_txt // n_casos} amostras × {len(ex)} modelos")]
    if tile_q:
        tiles.append(tile_q)
    tiles_html = '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="tl">{esc(a)}</div><div class="tv">{esc(b)}</div><div class="ts">{esc(c)}</div></div>'
        for a, b, c in tiles) + "</div>"
    arq = tabela(["modelo", "parâmetros", "camadas", "cabeças", "dimensão", "contexto", "lr"],
                 [[t["nome"], num(t["params"], 0), t["cfg"]["n_layer"], t["cfg"]["n_head"], t["cfg"]["n_embd"],
                   t["cfg"]["block_size"], f'{t["cfg"]["lr"]:g}'.replace('.', ',')] for t in tr], "num")
    sec = lambda k: "".join(f for kk, f in figs if kk == k)
    corpo = f"""
<header><h1>Modelos pequenos de linguagem em português: histórias infantis</h1>
<p class="sub">Relatório{'' if qual_html else ' parcial'} · gerado em {date.today().strftime('%d/%m/%Y')}{'' if qual_html else ' · sem as notas do avaliador LLM e humano'}</p></header>
{tiles_html}
<section><h2>1. Pré-treino</h2>
<p>Sete modelos do mesmo tipo (transformer só-decodificador, vocabulário BPE de 8 mil tokens), treinados nos mesmos
dados e com o mesmo número de tokens. Só o tamanho muda.</p>
{sec("treino")}
<details><summary>Arquitetura dos modelos</summary>{arq}</details></section>
<section><h2>2. Faixa etária</h2>
<p>Os textos gerados foram pedidos para quatro faixas (3-5, 6-8, 9-11 e 12-14 anos). A perda em cada faixa mostra
quanto o modelo "entende" cada tipo de texto, antes de qualquer ajuste por instrução.</p>
{sec("faixa")}</section>
<section><h2>3. Seguir pedidos (após SFT)</h2>
<p>Após o ajuste por instrução (30 mil pares pedido-texto), cada modelo escreveu {n_txt} textos para {n_casos}
pedidos inéditos, sorteados por tipo e público. Métricas automáticas, calculadas sem avaliador.</p>
{sec("bateria")}</section>
{qual_html or '<section><h2>4. Avaliação de qualidade</h2><p class="pendente">Pendente: notas do avaliador LLM e da avaliação humana.</p></section>'}
{mem_html}
<section><h2>{6 if mem_html else 5}. Exemplos</h2>
<p>Um pedido por grupo; clique para abrir. Modelos mostrados: {esc(", ".join(mostrar))}; todos os sete estão em
<code>relatorio/exemplos.md</code>. Nenhum exemplo faz parte da amostra de avaliação humana.</p>
{"".join(ex_html)}</section>
<section><h2>Método</h2><ul>
<li>Bateria: {n_casos} pedidos do conjunto de avaliação do SFT (nunca vistos), 10 por grupo tipo × público,
{n_txt // n_casos} amostras cada; temperatura 0,7, top-k 50, até 700 tokens, mesma semente para todos os modelos.</li>
<li>Perda por faixa: cada documento de validação avaliado sozinho a partir do início; média por token.</li>
<li>Referência: o texto escrito pelo modelo gerador para o mesmo pedido, medido com as mesmas métricas.</li>
</ul></section>"""
    (saida / "relatorio.html").write_text(PAGINA.replace("{{CORPO}}", corpo), encoding="utf-8")
    print(f"salvo em {saida / 'relatorio.html'} e {saida / 'exemplos.md'} ({len(exemplos)} exemplos)")


def secao_memorizacao(arq: Path, params: dict, xt) -> str:
    if not arq.exists():
        return ""
    d = json.loads(arq.read_text())
    g = d["grupos"]
    mods = [k for k in g if k in params]
    ref = g.get("referência")
    s = [{"nome": "pré-treino", "cor": "--s1", "pontos": [
        (params[m], g[m]["pre_frac_12"], f"{m} · pré-treino: {pct(g[m]['pre_frac_12'], 1)}") for m in mods]},
        {"nome": "SFT", "cor": "--s2", "pontos": [
            (params[m], g[m]["sft_frac_12"], f"{m} · SFT: {pct(g[m]['sft_frac_12'], 1)}") for m in mods]}]
    refs = [(ref["pre_frac_12"], f"referência, pré {pct(ref['pre_frac_12'], 1)}"),
            (ref["sft_frac_12"], f"referência, SFT {pct(ref['sft_frac_12'], 1)}")] if ref else []
    top = max(p[1] for x in s for p in x["pontos"])
    linhas = []
    for k in mods + (["referência"] if ref else []):
        r = g[k]
        linhas.append([f"<b>{k}</b>" if k == "referência" else k] +
                      [pct(r[f"pre_frac_{n}"], 1) for n in d["ns"]] +
                      [str(r["pre_maior_max"]), f"{r['pre_textos_48']}/{r['textos']}",
                       pct(r["sft_frac_12"], 1), str(r["sft_maior_max"])])
    fig = figura(
        "Quanto dos textos aparece igual no treino",
        "% das sequências de 12 tokens (~10 palavras) de cada texto que existem idênticas nos dados de treino.",
        grafico_linhas(s, xlog=True, xticks=xt, yticks=ticks(0, top + 0.02, 0.02), ydom=(0, math.ceil((top + 0.01) * 50) / 50),
                       yfmt=lambda v: pct(v), xtitulo="parâmetros", ytitulo="% no treino", refs=refs,
                       aria="A sobreposição com o treino é igual à dos textos de referência nunca vistos"),
        tabela(["grupo"] + [f"pré: % {n}-gramas" for n in d["ns"]] +
               ["pré: maior trecho (tokens)", "pré: textos com trecho ≥ 48", "SFT: % 12-gramas", "SFT: maior trecho"],
               linhas, "num"),
        legenda(s),
        "Linhas tracejadas: os textos de referência, escritos pelo gerador e nunca vistos no treino. Eles mostram "
        "quanta repetição de frases é natural em textos do mesmo estilo.")
    ex = d["exemplos"]
    maior = max(mods, key=lambda m: g[m]["pre_maior_max"])
    return (f'<section><h2>5. Os modelos decoram?</h2><p>Um modelo que decora repete trechos longos do treino. Todos os '
            f'textos da bateria foram comparados, por busca exata, com os {num(676, 0)} milhões de tokens do pré-treino e '
            f'os 30 mil textos do SFT.</p>{fig}'
            f'<p>Os modelos ficam no mesmo nível da referência: o 33M tem {pct(g[mods[-1]]["pre_frac_12"], 1)} das '
            f'sequências de 12 tokens no treino; a referência, {pct(ref["pre_frac_12"], 1) if ref else "-"}. Nenhum texto '
            f'tem trecho igual de 96 tokens ou mais. O maior trecho ({g[maior]["pre_maior_max"]} tokens, cerca de '
            f'{round(g[maior]["pre_maior_max"] * 0.8)} palavras) é uma abertura de fórmula, comum a muitos textos do '
            f'treino, e não uma história decorada:</p>'
            f'<blockquote>{esc(ex.get(f"{maior}|pre", "").strip())}</blockquote></section>')


def secao_qualidade(pasta: Path, params: dict, xt) -> tuple[str, tuple]:
    av = carregar_mod("09_avaliar_llm.py")
    notas = ler_jsonl(pasta / "notas_llm.jsonl")
    juiz = notas[0]["avaliador"].split(" ")[0].split(":", 1)[-1]
    por = defaultdict(list)
    for n in notas:
        por[n["execucao"]].append(n)
    execs = sorted((e for e in por if e != av.REF), key=tamanho)
    nome = {e: por[e][0]["modelo"] for e in execs}
    ref = por.get(av.REF, [])
    m6 = lambda n: sum(n[c] for c in CRIT6) / 6
    med = lambda ls, f=m6: sum(f(n) for n in ls) / len(ls)
    medc = lambda ls, c: media(ls, c) if any(n.get(c) is not None for n in ls) else None
    figs = []

    # humano
    dest = pasta / "avaliacao_humana"
    hum = av.ler_humanas(dest) if (dest / "chave.json").exists() else {}
    chave = json.loads((dest / "chave.json").read_text()) if hum else {}
    llm = {n["chave"]: n for n in notas}
    pessoa, hn = (next(iter(hum.items())) if hum else (None, {}))
    hpor = defaultdict(list)
    for cod, h in hn.items():
        hpor[chave[cod].split("|")[0]].append(sum(h[c] for c in CRIT6) / 6)

    # Q1: nota média por tamanho, LLM e humano
    s = [{"nome": f"LLM ({len(por[execs[0]])} textos)", "cor": "--s1", "pontos": [
        (params[nome[e]], med(por[e]), f"{nome[e]} · LLM: {num(med(por[e]))}") for e in execs]}]
    if hpor:
        s.append({"nome": f"humano ({len(hpor[execs[0]])} textos)", "cor": "--s2", "pontos": [
            (params[nome[e]], sum(hpor[e]) / len(hpor[e]), f"{nome[e]} · humano: {num(sum(hpor[e]) / len(hpor[e]))}")
            for e in execs if hpor.get(e)]})
    refs = [(med(ref), f"referência {num(med(ref), 1)}")] if ref else []
    linhas = [[nome[e], num(med(por[e])), num(sum(hpor[e]) / len(hpor[e])) if hpor.get(e) else "-"] for e in execs]
    if ref:
        linhas.append(["<b>referência</b>", num(med(ref)),
                       num(sum(hpor[av.REF]) / len(hpor[av.REF])) if hpor.get(av.REF) else "-"])
    figs.append(figura(
        "Nota média de qualidade por tamanho",
        f"Média dos 6 critérios (1 a 5). Avaliador LLM: {esc(juiz)}, sem saber qual modelo escreveu cada texto. "
        "Humano: amostra cega de 10 textos por modelo.",
        grafico_linhas(s, xlog=True, xticks=xt, yticks=[1, 2, 3, 4, 5], ydom=(1, 5), yfmt=lambda v: num(v, 0),
                       xtitulo="parâmetros", ytitulo="nota média", refs=refs,
                       aria="A nota média sobe com o tamanho do modelo e fica abaixo da referência"),
        tabela(["modelo", "LLM", "humano"], linhas, "num"), legenda(s),
        "Com só 10 textos por modelo, a média humana oscila; a do LLM usa todos os textos."))

    # Q2: por critério
    cores = [f"--s{i}" for i in range(1, 7)]
    s = [{"nome": NOME_CRIT[c], "cor": cor, "pontos": [
        (params[nome[e]], medc(por[e], c), f"{nome[e]} · {NOME_CRIT[c]}: {num(medc(por[e], c))}") for e in execs]}
        for c, cor in zip(CRIT6, cores)]
    crits = CRIT6 + ["fatos"]
    linhas = [[nome[e]] + [num(medc(por[e], c)) for c in crits] for e in execs]
    if ref:
        linhas.append(["<b>referência</b>"] + [num(medc(ref, c)) for c in crits])
    figs.append(figura(
        "Notas por critério (avaliador LLM)",
        "Média de cada critério por tamanho de modelo.",
        grafico_linhas(s, xlog=True, xticks=xt, yticks=[1, 2, 3, 4, 5], ydom=(1, 5), yfmt=lambda v: num(v, 0),
                       xtitulo="parâmetros", ytitulo="nota média", aria="Notas de cada critério por tamanho"),
        tabela(["modelo"] + [NOME_CRIT[c] for c in crits], linhas, "num"), legenda(s),
        "Coerência é o critério mais baixo em todos os tamanhos. \"Fatos\" vale só para textos sobre história "
        "e está apenas na tabela."))

    # Q3: adequação ao público por faixa pedida
    cores_o = ["--o1", "--o2", "--o3", "--o4"]
    filt = lambda f: (lambda n: f in (n["publico"] or ""))
    s = [{"nome": f"{f} anos", "cor": cor, "pontos": [
        (params[nome[e]], media(por[e], "adequacao_publico", filt(f)),
         f"{nome[e]} · {f} anos: {num(media(por[e], 'adequacao_publico', filt(f)))}") for e in execs]}
        for f, cor in zip(PUBLICOS, cores_o)]
    linhas = [[nome[e]] + [num(media(por[e], "adequacao_publico", filt(f))) for f in PUBLICOS] for e in execs]
    if ref:
        linhas.append(["<b>referência</b>"] + [num(media(ref, "adequacao_publico", filt(f))) for f in PUBLICOS])
    figs.append(figura(
        "Adequação ao público pedido",
        "Nota do critério \"adequação ao público\" (vocabulário, tema e tamanho adequados à faixa pedida), "
        "separada pela faixa etária do pedido.",
        grafico_linhas(s, xlog=True, xticks=xt, yticks=[1, 2, 3, 4, 5], ydom=(1, 5), yfmt=lambda v: num(v, 0),
                       xtitulo="parâmetros", ytitulo="nota", refs=[(media(ref, "adequacao_publico"),
                                                                    f"referência {num(media(ref, 'adequacao_publico'), 1)}")] if ref else [],
                       aria="Adequação ao público por faixa etária pedida"),
        tabela(["modelo"] + [f"{f} anos" for f in PUBLICOS], linhas, "num"), legenda(s)))

    # concordância humano x LLM
    conc = ""
    if hn:
        so_mod = {c for c in hn if not chave[c].startswith(av.REF)}
        lin = []
        for c in crits:
            pares = [(h[c], llm[chave[cod]][c], cod in so_mod) for cod, h in hn.items()
                     if h.get(c) is not None and llm[chave[cod]].get(c) is not None]
            x, y, _ = zip(*pares)
            pm = [(a, b) for a, b, m in pares if m]
            lin.append([NOME_CRIT[c], str(len(pares)), num(av.spearman(x, y)), num(av.spearman(*zip(*pm))),
                        pct(sum(a == b for a, b, _ in pares) / len(pares)),
                        pct(sum(abs(a - b) <= 1 for a, b, _ in pares) / len(pares)),
                        num(sum(a - b for a, b, _ in pares) / len(pares))])
        x = [sum(h[c] for c in CRIT6) / 6 for h in hn.values()]
        y = [m6(llm[chave[cod]]) for cod in hn]
        ordem_h = [sum(hpor[e]) / len(hpor[e]) for e in execs if hpor.get(e)]
        ordem_l = [med([llm[chave[c]] for c in hn if chave[c].startswith(e + "|")]) for e in execs if hpor.get(e)]
        idades = [(h["idade_estimada"], llm[chave[cod]]["idade_estimada"]) for cod, h in hn.items()]
        usadas = [i for i in av.IDADES if any(i in p for p in idades)]
        cont = defaultdict(int)
        for a, b in idades:
            cont[(a, b)] += 1
        mat = tabela(["humano \\ LLM"] + usadas, [[a] + [str(cont[(a, b)]) for b in usadas] for a in usadas], "num")
        conc = (f'<figure><figcaption><h3>Concordância entre humano e LLM</h3><p class="sub">{len(hn)} textos avaliados '
                f'pelos dois, às cegas. Spearman: 1 = mesma ordem; 0 = sem relação.</p></figcaption>'
                f'<div class="tiles">'
                f'<div class="tile"><div class="tl">ordem dos modelos</div><div class="tv">{num(av.spearman(ordem_h, ordem_l))}</div>'
                f'<div class="ts">Spearman entre as médias dos 7 modelos (sem a referência)</div></div>'
                f'<div class="tile"><div class="tl">texto a texto</div><div class="tv">{num(av.spearman(x, y))}</div>'
                f'<div class="ts">Spearman da média dos 6 critérios</div></div>'
                f'<div class="tile"><div class="tl">notas a até 1 ponto</div><div class="tv">'
                f'{pct(sum(abs(a - b) <= 1 for h, cod in zip(hn.values(), hn) for a, b in ((h[c], llm[chave[cod]][c]) for c in CRIT6)) / (6 * len(hn)))}</div>'
                f'<div class="ts">nos 6 critérios</div></div></div>'
                + tabela(["critério", "n", "Spearman", "Spearman sem referências", "nota igual", "a até 1 ponto",
                          "humano − LLM"], lin, "num") +
                '<p class="nota">Sem as referências, a escala fica mais estreita (quase todos os textos entre 1 e 4) e a '
                'correlação cai. Em "fatos", quase todos os textos dos modelos têm nota 1, o que deixa a correlação baixa '
                'mesmo com notas parecidas.</p>'
                f'<details><summary>Faixa etária do autor estimada: humano (linhas) × LLM (colunas)</summary>{mat}'
                '<p class="nota">A pergunta, como no TinyStories, é a idade que o <i>autor</i> parece ter. O LLM quase não '
                'usa "3-5" e fica uma faixa acima do humano, mas a ordem é parecida. Por medir o autor e não o público, '
                'essa estimativa não serve para dizer se o texto respeita a faixa pedida; para isso use '
                '"adequação ao público".</p></details></figure>')

    dist = tabela(["modelo"] + av.IDADES[:4],
                  [[nome[e]] + [pct(sum(n["idade_estimada"] == i for n in por[e]) / len(por[e])) for i in av.IDADES[:4]]
                   for e in execs] +
                  ([["<b>referência</b>"] + [pct(sum(n["idade_estimada"] == i for n in ref) / len(ref))
                                             for i in av.IDADES[:4]]] if ref else []), "num")
    html_ = (f'<section><h2>4. Avaliação de qualidade</h2><p>Cada texto da bateria recebeu notas de 1 a 5 de um '
             f'avaliador LLM ({esc(juiz)}, de outra família que não a do gerador), com uma rubrica fixa, como no '
             f'GPT-Eval do TinyStories. Uma amostra cega de {len(hn)} textos foi avaliada também por uma pessoa, para '
             f'medir se o avaliador é confiável.</p>{"".join(figs)}{conc}'
             f'<details><summary>Idade do autor estimada pelo LLM (maturidade da escrita), por modelo</summary>{dist}'
             f'</details></section>')
    tile = ("nota de qualidade", f"{num(med(por[execs[0]]), 1)} → {num(med(por[execs[-1]]), 1)}",
            f"{nome[execs[0]]} → {nome[execs[-1]]}, de 1 a 5" + (f"; referência {num(med(ref), 1)}" if ref else ""))
    return html_, tile


PAGINA = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Relatório: modelos pequenos em português</title>
<style>
:root{color-scheme:light;
 --page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
 --border:rgba(11,11,11,.10);
 --s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--s7:#6250d6;
 --o1:#86b6ef;--o2:#3987e5;--o3:#1c5cab;--o4:#0d366b}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;
 --page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;
 --border:rgba(255,255,255,.10);
 --s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--s7:#9085e9;
 --o1:#b7d3f6;--o2:#6da7ec;--o3:#2a78d6;--o4:#184f95}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin:40px 0 8px}h3{font-size:16px;margin:0}
.sub{color:var(--ink2);margin:2px 0 0;font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tl{color:var(--ink2);font-size:13px}.tv{font-size:24px;font-weight:600;margin:2px 0}.ts{color:var(--muted);font-size:12.5px}
figure{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px 18px 10px;margin:18px 0}
figcaption,.grafico,.legenda{break-inside:avoid;break-after:avoid}
.grafico{width:100%;height:auto;display:block;margin-top:6px}
.grade{stroke:var(--grid);stroke-width:1}.eixo{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4}
.tick{fill:var(--muted);font-size:11.5px;font-variant-numeric:tabular-nums}
.titulo-eixo{fill:var(--ink2);font-size:12px}.rotulo{fill:var(--ink2);font-size:12px}
.guia{stroke:var(--muted);stroke-width:1}
.linha{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ponto{stroke:var(--surface);stroke-width:2}
.alvo{fill:transparent;cursor:default}
.legenda{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:10px;font-size:13px;color:var(--ink2)}
.legenda i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.nota{color:var(--ink2);font-size:13px;margin:6px 0}
details{margin:8px 0}summary{cursor:pointer;color:var(--ink2);font-size:13.5px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}
th,td{border-bottom:1px solid var(--grid);padding:5px 8px;text-align:left}
table.num td:not(:first-child),table.num th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--ink2);font-weight:600}
#dica{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--border);
 border-radius:6px;padding:5px 9px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:9}
.exemplo{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.exemplo summary{color:var(--ink);font-size:14.5px}
.pedido{white-space:pre-wrap;background:var(--page);border-radius:6px;padding:10px;font-size:12.5px;color:var(--ink2)}
.colunas{display:grid;grid-template-columns:1fr;gap:14px}
.col{border-top:1px solid var(--grid);padding-top:6px;font-size:14px}.col p{margin:4px 0}
.col h4{margin:4px 0;font-size:14px}.meta{color:var(--muted);font-weight:400;font-size:12px}
.pendente{border-left:3px solid var(--axis);padding:6px 12px;color:var(--ink2)}
code{font-size:13px}
blockquote{margin:8px 0;padding:8px 14px;border-left:3px solid var(--axis);color:var(--ink2);white-space:pre-wrap}
@media (max-width:640px){.tiles{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:#fff}main{max-width:none;padding:0}figure,.tile,.exemplo{border-color:#ccc}
 summary{list-style:none}#dica{display:none}h2{break-after:avoid}}
</style></head><body><main>{{CORPO}}</main><div id="dica" role="tooltip"></div>
<script>
const d=document.getElementById('dica');
document.addEventListener('mouseover',e=>{const t=e.target.closest('[data-dica]');if(!t){d.style.display='none';return}
 d.textContent=t.dataset.dica;d.style.display='block'});
document.addEventListener('mousemove',e=>{if(d.style.display==='block'){
 const x=Math.min(e.clientX+14,innerWidth-d.offsetWidth-8);d.style.left=x+'px';d.style.top=(e.clientY+14)+'px'}});
addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(x=>x.open=true));
</script></body></html>
"""

if __name__ == "__main__":
    main()
