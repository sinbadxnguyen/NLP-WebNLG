"""Build a self-contained Kaggle notebook: every source file is written with %%writefile,
so the kernel needs no GitHub repo or uploaded dataset.

    python tools/make_kaggle_notebook.py --run base --config configs/base.json --out kaggle/base
Then:  kaggle kernels push -p kaggle/base
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["text2triples/__init__.py", "text2triples/data.py", "text2triples/tokenizer.py",
         "text2triples/model.py", "text2triples/augment.py","text2triples/decoding.py", "text2triples/generate.py",
         "text2triples/metrics.py", "text2triples/export.py","text2triples/utils.py", "text2triples/train.py",
         "text2triples/predict.py", "text2triples/plot_loss.py", "tests/sanity_check.py",
         "configs/base.json", "configs/prenorm.json"]


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="base")
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--extra", default="", help="extra CLI args for train")
    ap.add_argument("--beams", default="1,3,5")
    ap.add_argument("--slug", default="nlp-text2triples-parta-base")
    ap.add_argument("--title", default="NLP Text2Triples partA base")
    ap.add_argument("--username", required=True)
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    ap.add_argument("--out", default="kaggle/base")
    a = ap.parse_args()

    cells = [code("import os\nos.makedirs('/kaggle/working/partA', exist_ok=True)\n"
                  "os.chdir('/kaggle/working/partA')\n"
                  "for d in ('text2triples', 'tests', 'configs'):\n    os.makedirs(d, exist_ok=True)\n"
                  "!pip -q install \"tokenizers>=0.19,<1.0\" \"datasets>=2.19\"\n!nvidia-smi")]
    for f in FILES:
        with open(os.path.join(ROOT, f), encoding="utf-8-sig") as fh:
            body = fh.read()
        cells.append(code(f"%%writefile {f}\n{body}"))
    run = f"runs/{a.run}"
    cells += [
        code("!python -u tests/sanity_check.py"),
        code(f"!python -u -m text2triples.train --config {a.config} --out {run} {a.extra}"),
        code(f"!python -u -m text2triples.predict --run {run} --split validation --beam_sizes {a.beams} --fp16"),
        code(f"!python -u -m text2triples.predict --run {run} --split test --beam_sizes {a.beams} --fp16"),
        code(f"!python -u -m text2triples.plot_loss {run} --out {run}/loss.png\n"
             f"!rm -f {run}/last.pt\n!cat {run}/run_info.json\n!cat {run}/predictions/*_decoding_comparison.csv\n"
             f"!ls -lh {run} {run}/predictions"),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "notebook.ipynb"), "w", encoding="utf-8") as fh:
        json.dump(nb, fh, ensure_ascii=False, indent=1)
    meta = {"id": f"{a.username}/{a.slug}", "title": a.title, "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": a.accelerator,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    with open(os.path.join(a.out, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
