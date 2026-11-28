"""Utilitários compartilhados pelos scripts de treino.

Fluxo completo (na raiz do lab_tiny):
  01_split_sft.py       separa o conjunto de SFT (fora do pré-treino)
  02_train_tokenizer.py treina o(s) tokenizador(es) BPE
  03_create_models.py   gera as configurações das arquiteturas (1M ... 33M)
  04_encode.py          codifica o corpus em .bin (uint16) para o pré-treino
  05_pretrain.py        pré-treino de um modelo
  06_sft.py             ajuste fino (SFT) com pedido -> texto
  generate.py           gera textos a partir de um checkpoint
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset_lab" / "data"
CORPUS = DATA / "corpus_3gb"
WORK = DATA / "treino"                 # sft/, tokenizers/, tokens/
CONFIGS = Path(__file__).resolve().parent / "configs"
RUNS = ROOT / "runs"                   # checkpoints e logs
EXT_VALIDATION = DATA / "ext_tinystories_ptbr" / "validation"

# fonte (pasta em corpus_3gb) -> grupo usado nas métricas
SOURCES = {
    "tiny_runpod_sls": "gerados",
    "tiny": "gerados",
    "ext_historinhas": "historinhas",
    "ext_tinystories_ptbr": "tinystories",
}
GENERATED = ["tiny_runpod_sls", "tiny"]

# tokens especiais (ids 0..3, nesta ordem, em todos os tokenizadores)
EOT = "<|endoftext|>"
PAD = "<|pad|>"
PEDIDO = "<|pedido|>"
RESPOSTA = "<|resposta|>"
SPECIAL_TOKENS = [EOT, PAD, PEDIDO, RESPOSTA]

VAL_FRACTION = 0.005   # 0,5% de cada fonte vai para validação do pré-treino
SPLIT_SEED = "lab_tiny_v1"


# --------------------------------------------------------------------------- #
# Divisões determinísticas (independem do tokenizador e da ordem de leitura)
# --------------------------------------------------------------------------- #
def unit_hash(key: str, salt: str = SPLIT_SEED) -> float:
    """Número em [0, 1) derivado de forma estável de `key`."""
    h = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def is_val(doc_id: str) -> bool:
    return unit_hash(doc_id, SPLIT_SEED + ":val") < VAL_FRACTION


# --------------------------------------------------------------------------- #
# Leitura do corpus
# --------------------------------------------------------------------------- #
def source_files(source: str, corpus: Path = CORPUS) -> list[str]:
    return sorted(glob.glob(str(corpus / source / "stage_*" / "part-*.jsonl")))


def iter_corpus(sources=None, corpus: Path = CORPUS):
    """Gera (fonte, registro) para todas as fontes, na ordem dos arquivos."""
    for src in sources or SOURCES:
        for path in source_files(src, corpus):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield src, json.loads(line)


def load_excluded_ids(path: Path | None = None) -> set[str]:
    path = path or WORK / "sft" / "excluir_do_pretreino.txt"
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text(encoding="utf-8").split() if x.strip()}


# --------------------------------------------------------------------------- #
# Formato do SFT
# --------------------------------------------------------------------------- #
def _join(v) -> str:
    return ", ".join(v) if isinstance(v, list) else str(v)


def compact_prompt(rec: dict) -> str:
    """Pedido curto montado a partir de `meta`, no espírito do TinyStories-Instruct.

    O prompt original (~115 palavras de instruções para um modelo grande) gasta
    contexto com regras que um modelo de 1M a 33M não consegue seguir; aqui ficam
    só as características que o texto de fato carrega.
    """
    m = rec.get("meta", {})
    if rec.get("type") == "fato_historico":
        fields = [("Tipo", "texto sobre história"), ("Tema", m.get("tema")), ("Foco", m.get("foco")),
                  ("Público", m.get("publico")), ("Formato", m.get("formato")),
                  ("Analogia", m.get("analogia")), ("Palavra", m.get("palavra")),
                  ("Tom", m.get("tom")), ("Tamanho", m.get("tamanho"))]
    else:
        fields = [("Tipo", "história"), ("Público", m.get("publico")), ("Palavras", m.get("palavras")),
                  ("Personagens", m.get("personagens")), ("Cenário", m.get("cenario")),
                  ("Tom", m.get("tom")), ("Estilo", m.get("estilo")), ("Problema", m.get("conflito")),
                  ("Características", m.get("caracteristicas")), ("Final", m.get("final")),
                  ("Tamanho", m.get("tamanho"))]
    return "\n".join(f"{k}: {_join(v)}" for k, v in fields if v)


def sft_prefix(prompt: str) -> str:
    """Parte do exemplo que NÃO entra na perda: pedido + marcador de resposta."""
    return f"{PEDIDO}{prompt.strip()}\n{RESPOSTA}"


def sft_answer(text: str) -> str:
    """Parte do exemplo que entra na perda: o texto + fim de documento."""
    return f"{text.strip()}{EOT}"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rel_path(p) -> str:
    """Caminho relativo à raiz do lab_tiny (portável entre máquinas, ex.: PC -> RunPod)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def resolve_tokenizer(p) -> Path:
    """Acha a pasta do tokenizador: relativo à raiz, absoluto, ou pelo nome em WORK/tokenizers."""
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    if not (p / "tokenizer.json").exists():
        alt = WORK / "tokenizers" / p.name
        if (alt / "tokenizer.json").exists():
            return alt
    return p
