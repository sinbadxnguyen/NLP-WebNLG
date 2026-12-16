"""Entity-substitution data augmentation (improvement, task A5).

Error analysis showed the from-scratch model memorises the 3,210 training entities
(each occurs ~65 times) and ignores the input when a test text mentions a new entity.
Here, entities whose surface form occurs verbatim in the text are replaced - in the
text AND in the triples, consistently - by a random new name. The model can then only
get the triple right by reading the name from the input, which is the skill needed
for unseen test entities. Only training-split data is used to build the name pool.

Replacement names are either
  * another training entity of a different example (swap), or
  * a synthetic name of 1-3 capitalised words sampled from the training texts, or
  * for numbers, a random number with the same format (digits, decimals).
"""
from __future__ import annotations

import random
import re

from .data import Example

_NUM = re.compile(r"^-?\d+(\.\d+)?$")
_WORD = re.compile(r"^[A-Z][a-z]{2,}$")


class EntityAugmenter:
    def __init__(self, train: list[Example], seed: int = 0):
        self.rng = random.Random(seed)
        words, ents = set(), set()
        for e in train:
            words.update(w.strip(".,;:()\"'") for w in e.text.split())
            for s, _, o in e.triples:
                for x in (s, o):
                    if not _NUM.match(x.strip('"')):
                        ents.add(x.strip('"').replace("_", " "))
        self.words = sorted(w for w in words if _WORD.match(w))
        self.entities = sorted(x for x in ents if 2 < len(x) < 40 and "(" not in x)

    def _new_name(self, old: str) -> str:
        r = self.rng
        if _NUM.match(old):
            int_part, _, dec = old.lstrip("-").partition(".")
            new = str(r.randint(10 ** (len(int_part) - 1) if len(int_part) > 1 else 0, 10 ** len(int_part) - 1))
            if dec:
                new += "." + "".join(r.choice("0123456789") for _ in dec)
            return ("-" if old.startswith("-") else "") + new
        if r.random() < 0.5:
            return r.choice(self.entities)
        return " ".join(r.choice(self.words) for _ in range(r.choice((1, 2, 2, 3))))

    def __call__(self, ex: Example, p_entity: float = 0.7) -> Example:
        text = ex.text
        mapping: dict[str, str] = {}
        # longest surface forms first so 'Aarhus Airport' is handled before 'Aarhus'
        cands = sorted({x for s, _, o in ex.triples for x in (s, o)}, key=len, reverse=True)
        for x in cands:
            quoted = x.startswith('"') and x.endswith('"') and len(x) > 1
            surf = x[1:-1] if quoted else x
            surf = surf.replace("_", " ")
            if len(surf) < 2 or self.rng.random() > p_entity:
                continue
            pat = re.compile(r"(?<![\w])" + re.escape(surf) + r"(?![\w])")
            if not pat.search(text) or any(surf in v for v in mapping.values()):
                continue
            new = self._new_name(surf)
            text = pat.sub(lambda _m: new, text)
            mapping[x] = f'"{new}"' if quoted else (new if _NUM.match(new) and not quoted else new.replace(" ", "_"))
        if not mapping:
            return ex
        # reject if a kept entity lost its mention (it was inside a replaced longer name)
        for x in cands:
            if x in mapping:
                continue
            surf = x.strip('"').replace("_", " ")
            if surf in ex.text and surf not in text:
                return ex
        triples = [(mapping.get(s, s), p, mapping.get(o, o)) for s, p, o in ex.triples]
        return Example(id=ex.id + "#aug", text=text, triples=triples, category=ex.category, split=ex.split)


def build_val_aug(train: list[Example], val: list[Example], seed: int = 42) -> list[Example]:
    """Fixed entity-substituted copy of validation (texts where at least one entity was replaced).

    A proxy for test texts about unseen entities, built from train + validation only.
    Deterministic: the same call always returns the same texts.
    """
    aug = EntityAugmenter(train, seed=seed)
    aug.rng.seed(12345)
    out = [aug(e, 1.0) for e in val]
    return [e for e in out if e.id.endswith("#aug")]


def augment_split(examples: list[Example], aug: EntityAugmenter, p_example: float, p_entity: float) -> list[Example]:
    """Returns originals + augmented copies of a random p_example fraction."""
    out = list(examples)
    for e in examples:
        if aug.rng.random() < p_example:
            a = aug(e, p_entity)
            if a is not e:
                out.append(a)
    return out
