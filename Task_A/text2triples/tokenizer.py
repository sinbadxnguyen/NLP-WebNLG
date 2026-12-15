"""Byte-level BPE tokenizer trained ONLY on the training split (task A1).

One shared vocabulary is used for the encoder (English text) and the decoder
(linearised triples), which lets the model tie the source embedding, target
embedding and output projection as in Vaswani et al. (2017), Sec. 3.4.

Usage:
    python -m text2triples.tokenizer --out runs/tokenizer --vocab_size 16000
Outputs:
    <out>/tokenizer.json        (Hugging Face `tokenizers` format)
    <out>/special_tokens.json   (ids of PAD/BOS/EOS/UNK/<S>/<P>/<O> -> hand to member C)
    <out>/vocab.txt             (id \t token, human readable)
"""
from __future__ import annotations

import argparse
import json
import os

from .data import (BOS_TOK, EOS_TOK, O_TOK, P_TOK, PAD_TOK, S_TOK, SPECIAL_TOKENS, U_TOK, UNK_TOK,
                   linearize, load_examples)


class Text2TripleTokenizer:
    def __init__(self, tk):
        self.tk = tk
        self.pad_id = tk.token_to_id(PAD_TOK)
        self.bos_id = tk.token_to_id(BOS_TOK)
        self.eos_id = tk.token_to_id(EOS_TOK)
        self.unk_id = tk.token_to_id(UNK_TOK)
        self.s_id = tk.token_to_id(S_TOK)
        self.p_id = tk.token_to_id(P_TOK)
        self.o_id = tk.token_to_id(O_TOK)
        self.u_id = tk.token_to_id(U_TOK)  # None for tokenizers trained before <U> existed
        assert self.pad_id == 0, "PAD must have id 0"

    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        """Decode up to (not including) the first EOS; keeps <S>/<P>/<O> markers."""
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(i)
        # decode piece by piece around the markers so spacing stays clean
        text, buf = [], []
        markers = {self.s_id: S_TOK, self.p_id: P_TOK, self.o_id: O_TOK}
        if self.u_id is not None:
            markers[self.u_id] = U_TOK
        for i in out:
            if i in markers:
                if buf:
                    text.append(self.tk.decode(buf).strip())
                    buf = []
                text.append(markers[i])
            else:
                buf.append(i)
        if buf:
            text.append(self.tk.decode(buf).strip())
        return " ".join(text)

    def special_ids(self) -> dict:
        return {"PAD": self.pad_id, "BOS": self.bos_id, "EOS": self.eos_id, "UNK": self.unk_id,
                "S": self.s_id, "P": self.p_id, "O": self.o_id, "U": self.u_id, "vocab_size": self.vocab_size}

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str) -> "Text2TripleTokenizer":
        from tokenizers import Tokenizer

        f = os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path
        return cls(Tokenizer.from_file(f))

    @classmethod
    def train(cls, texts: list[str], vocab_size: int, min_frequency: int = 2) -> "Text2TripleTokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tk = Tokenizer(models.BPE(unk_token=UNK_TOK))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency,
                                      special_tokens=SPECIAL_TOKENS,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      show_progress=False)
        tk.train_from_iterator(texts, trainer=trainer)
        return cls(tk)

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self.tk.save(os.path.join(out_dir, "tokenizer.json"))
        with open(os.path.join(out_dir, "special_tokens.json"), "w", encoding="utf-8") as f:
            json.dump(self.special_ids(), f, indent=2)
        vocab = sorted(self.tk.get_vocab().items(), key=lambda kv: kv[1])
        with open(os.path.join(out_dir, "vocab.txt"), "w", encoding="utf-8") as f:
            for tok, i in vocab:
                f.write(f"{i}\t{tok}\n")


def build_tokenizer(train_examples, vocab_size: int, out_dir: str | None = None,
                    split_underscore: bool = False) -> Text2TripleTokenizer:
    texts = []
    for e in train_examples:  # TRAIN split only
        texts.append(e.text)
        texts.append(linearize(e.triples, split_underscore))
    tok = Text2TripleTokenizer.train(texts, vocab_size)
    if out_dir:
        tok.save(out_dir)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/tokenizer")
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--data_dir", default=None, help="folder with member C's {split}.jsonl (optional)")
    args = ap.parse_args()
    train = load_examples("train", args.data_dir)
    tok = build_tokenizer(train, args.vocab_size, args.out)
    print(f"trained on {len(train)} training examples -> vocab {tok.vocab_size}")
    print(json.dumps(tok.special_ids(), indent=2))
    sample = train[0]
    lin = linearize(sample.triples)
    ids = tok.encode(lin)
    print("example target :", lin)
    print("ids            :", ids[:40], "...")
    print("decoded        :", tok.decode(ids))


if __name__ == "__main__":
    main()
