"""WebNLG+ 2020 loading, triple linearisation/parsing, Dataset and DataLoader.

Task direction: text (English) -> set of (subject, predicate, object) triples.

Target linearisation (shared with the whole group, see README):
    <S> Aarhus_Airport <P> cityServed <O> "Aarhus, Denmark" <S> ...
Entity / relation strings are kept EXACTLY as in WebNLG so that a parsed
prediction can be compared character-by-character with the gold triples.

Two input sources are supported:
  1. Hugging Face hub `GEM/web_nlg` (config "en"), downloaded automatically.
  2. JSONL files prepared by member C: one object per line with fields
        {"id": str, "text": str, "triples": [[s, p, o], ...], "category": str, "split": str}
     placed as <data_dir>/{train,validation,test}.jsonl
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch.utils.data import Dataset, Sampler

S_TOK, P_TOK, O_TOK = "<S>", "<P>", "<O>"
U_TOK = "<U>"  # stands for "_" inside entity names when split_underscore=True
PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK, S_TOK, P_TOK, O_TOK, U_TOK]

SPLITS = ("train", "validation", "test")


# --------------------------------------------------------------------------- #
# Example container
# --------------------------------------------------------------------------- #
@dataclass
class Example:
    id: str
    text: str
    triples: list[tuple[str, str, str]]
    category: str = ""
    split: str = ""
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Linearisation / parsing
# --------------------------------------------------------------------------- #
def split_triple_string(t: str) -> tuple[str, str, str]:
    """'Aarhus_Airport | cityServed | "Aarhus, Denmark"' -> tuple of 3 stripped strings."""
    parts = [x.strip() for x in t.split(" | ")]
    if len(parts) != 3:  # very rare: fall back to plain '|'
        parts = [x.strip() for x in t.split("|")]
        if len(parts) > 3:
            parts = [parts[0], parts[1], "|".join(parts[2:]).strip()]
    if len(parts) != 3:
        raise ValueError(f"Cannot split triple: {t!r}")
    return parts[0], parts[1], parts[2]


def _split_us(x: str) -> str:
    """'Ciudad_Ayala' -> 'Ciudad<U> Ayala' so its sub-words match the text 'Ciudad Ayala'.
    No space before the marker: byte-level BPE would otherwise emit a useless 'Ġ' token."""
    return x.replace("_", f"{U_TOK} ")


def _join_us(x: str) -> str:
    """Inverse of _split_us (also tolerant to missing spaces around <U>)."""
    return re.sub(rf"\s*{re.escape(U_TOK)}\s*", "_", x)


def linearize(triples: Iterable[tuple[str, str, str]], split_underscore: bool = False) -> str:
    if not split_underscore:  # baseline format (kept for reproducibility of runs/base)
        return " ".join(f"{S_TOK} {s} {P_TOK} {p} {O_TOK} {o}" for s, p, o in triples)
    # compact format: markers glued to the previous word -> no stray space tokens
    return "".join(f"{S_TOK} {_split_us(s)}{P_TOK} {_split_us(p)}{O_TOK} {_split_us(o)}" for s, p, o in triples)


_TRIPLE_RE = re.compile(r"<S>(.*?)<P>(.*?)<O>(.*?)(?=<S>|$)", re.S)


def parse_triples(text: str) -> tuple[list[tuple[str, str, str]], bool]:
    """Parse a linearised string back into triples.

    Returns (triples, ok). `ok` is False when the string is malformed: text
    that does not belong to any triple, an empty field, or a marker appearing
    in the wrong order. Well-formed triples are still returned when possible,
    so the scorer can count partial credit while also reporting format errors.
    Duplicate triples are removed (order of first occurrence kept).
    """
    text = text.replace(EOS_TOK, " ").replace(BOS_TOK, " ").replace(PAD_TOK, " ").strip()
    triples: list[tuple[str, str, str]] = []
    ok = True
    if not text:
        return [], False
    if not text.startswith(S_TOK):
        ok = False
    consumed = 0
    for m in _TRIPLE_RE.finditer(text):
        if text[consumed:m.start()].strip():
            ok = False
        consumed = m.end()
        s, p, o = (_join_us(x).strip() for x in m.groups())
        if not s or not p or not o or any(t in x for x in (s, p, o) for t in (S_TOK, P_TOK, O_TOK)):
            ok = False
            continue
        if (s, p, o) not in triples:
            triples.append((s, p, o))
    if text[consumed:].strip():
        ok = False
    if not triples:
        ok = False
    return triples, ok


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_hf_split(split: str, cache_dir: str | None = None):
    from datasets import load_dataset

    errors = []
    # The GEM repo uses a loading script, which datasets>=4 refuses to run. Read the
    # hub's auto-converted parquet files first; fall back to the script for old versions.
    url = f"hf://datasets/GEM/web_nlg@refs%2Fconvert%2Fparquet/en/{split}/0000.parquet"
    attempts = [lambda: load_dataset("parquet", data_files={split: url}, split=split, cache_dir=cache_dir),
                lambda: load_dataset("GEM/web_nlg", "en", split=split, cache_dir=cache_dir, trust_remote_code=True)]
    for fn in attempts:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
    raise RuntimeError("Could not load GEM/web_nlg:\n" + "\n".join(errors))


def load_examples(split: str, data_dir: str | None = None, cache_dir: str | None = None,
                  all_references: bool = False) -> list[Example]:
    """Load one split as a list of Example.

    If `data_dir/<split>.jsonl` exists (member C's export) it is used, else the
    HF dataset. For validation/test the HF rows hold one entry with several
    reference texts; by default only `target` (first reference) is used so that
    each WebNLG entry is evaluated once. `all_references=True` expands them.
    """
    if data_dir:
        path = os.path.join(data_dir, f"{split}.jsonl")
        if os.path.exists(path):
            out = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    out.append(Example(id=str(d["id"]), text=d["text"],
                                       triples=[tuple(t) for t in d["triples"]],
                                       category=d.get("category", ""), split=split))
            return out

    ds = _load_hf_split(split, cache_dir)
    out: list[Example] = []
    for row in ds:
        triples = [split_triple_string(t) for t in row["input"]]
        texts = [row["target"]]
        if all_references and row.get("references"):
            texts = list(dict.fromkeys([row["target"], *row["references"]]))
        for k, txt in enumerate(texts):
            if not txt or not txt.strip():
                continue
            ex_id = row["gem_id"] if k == 0 else f"{row['gem_id']}#ref{k}"
            out.append(Example(id=ex_id, text=txt.strip(), triples=triples,
                               category=row.get("category", ""), split=split,
                               extra={"webnlg_id": row.get("webnlg_id", "")}))
    return out


def save_jsonl(examples: list[Example], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({"id": e.id, "text": e.text, "triples": [list(t) for t in e.triples],
                                "category": e.category, "split": e.split}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Torch dataset
# --------------------------------------------------------------------------- #
class TripleDataset(Dataset):
    """Pre-tokenises source text and linearised target.

    Each item: src_ids (no BOS, ends with EOS), tgt_ids (raw target ids, no BOS/EOS).
    Decoder input / labels are built in `collate` (teacher forcing, shift by one).
    """

    def __init__(self, examples: list[Example], tokenizer, max_src_len: int, max_tgt_len: int,
                 split_underscore: bool = False):
        self.examples = examples
        self.tok = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        src_texts = [e.text for e in examples]
        tgt_texts = [linearize(e.triples, split_underscore) for e in examples]
        src_enc = tokenizer.encode_batch(src_texts)
        tgt_enc = tokenizer.encode_batch(tgt_texts)
        self.src = [ids[: max_src_len - 1] + [tokenizer.eos_id] for ids in src_enc]
        self.tgt = [ids[: max_tgt_len - 1] for ids in tgt_enc]  # +1 for BOS/EOS later
        self.n_truncated_src = sum(len(ids) > max_src_len - 1 for ids in src_enc)
        self.n_truncated_tgt = sum(len(ids) > max_tgt_len - 1 for ids in tgt_enc)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return {"idx": i, "src": self.src[i], "tgt": self.tgt[i]}


def make_collate(pad_id: int, bos_id: int, eos_id: int):
    def collate(batch):
        bsz = len(batch)
        max_s = max(len(b["src"]) for b in batch)
        max_t = max(len(b["tgt"]) for b in batch) + 1
        src = torch.full((bsz, max_s), pad_id, dtype=torch.long)
        dec_in = torch.full((bsz, max_t), pad_id, dtype=torch.long)
        labels = torch.full((bsz, max_t), pad_id, dtype=torch.long)
        for i, b in enumerate(batch):
            s, t = b["src"], b["tgt"]
            src[i, : len(s)] = torch.tensor(s)
            dec_in[i, : len(t) + 1] = torch.tensor([bos_id] + t)   # <bos> y1 ... yn
            labels[i, : len(t) + 1] = torch.tensor(t + [eos_id])   # y1 ... yn <eos>
        return {"idx": torch.tensor([b["idx"] for b in batch]), "src": src,
                "dec_in": dec_in, "labels": labels}

    return collate


class BucketBatchSampler(Sampler):
    """Groups examples of similar length to reduce padding (shuffled every epoch)."""

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
        chunk = self.batch_size * 50
        batches = []
        for i in range(0, len(idx), chunk):
            part = sorted(idx[i:i + chunk], key=lambda j: self.lengths[j])
            batches += [part[k:k + self.batch_size] for k in range(0, len(part), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        chunk = self.batch_size * 50
        n = len(self.lengths)
        return sum((min(chunk, n - i) + self.batch_size - 1) // self.batch_size for i in range(0, n, chunk))
