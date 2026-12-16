"""Build a Kaggle notebook that re-decodes finished runs on the entity-substituted validation set.

The training kernels are attached as inputs (kernel_sources), so their best.pt files are read
directly from /kaggle/input - nothing is downloaded or uploaded by hand.

    python tools/make_eval_notebook.py --username <kaggle-user> --runs base uscore copy aug_uscore aug_copy
    kaggle kernels push -p kaggle/eval_valaug --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import json
import os

from make_kaggle_notebook import FILES, ROOT, code

SLUG = {"base": "nlp-text2triples-parta-base", "uscore": "nlp-text2triples-parta-uscore",
        "copy": "nlp-text2triples-parta-copy", "aug_uscore": "nlp-text2triples-parta-aug-uscore",
        "aug_copy": "nlp-text2triples-parta-aug-copy"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True)
    ap.add_argument("--runs", nargs="+", default=list(SLUG))
    ap.add_argument("--beams", default="1,3,5")
    ap.add_argument("--out", default="kaggle/eval_valaug")
    a = ap.parse_args()
    cells = [code("import os\nos.makedirs('/kaggle/working/partA', exist_ok=True)\n"
                  "os.chdir('/kaggle/working/partA')\n"
                  "for d in ('text2triples', 'tests', 'configs'):\n    os.makedirs(d, exist_ok=True)\n"
                  "!pip -q install \"tokenizers>=0.19,<1.0\" \"datasets>=2.19\"\n!nvidia-smi")]
    for f in FILES:
        with open(os.path.join(ROOT, f), encoding="utf-8-sig") as fh:
            cells.append(code(f"%%writefile {f}\n{fh.read()}"))
    cells.append(code(
        "import glob, os, shutil, subprocess\n"
        f"RUNS = {a.runs!r}\n"
        "for run in RUNS:\n"
        "    hits = glob.glob(f'/kaggle/input/**/runs/{run}/best.pt', recursive=True)\n"
        "    assert hits, f'checkpoint of {run} not found under /kaggle/input'\n"
        "    src = os.path.dirname(hits[0])\n"
        "    dst = f'runs/{run}'\n"
        "    os.makedirs(dst, exist_ok=True)\n"
        "    os.symlink(os.path.join(src, 'best.pt'), os.path.join(dst, 'best.pt')) if not os.path.exists(os.path.join(dst, 'best.pt')) else None\n"
        "    shutil.copytree(os.path.join(src, 'tokenizer'), os.path.join(dst, 'tokenizer'), dirs_exist_ok=True)\n"
        "    print(run, '<-', src)\n"
        f"    subprocess.run(['python', '-u', '-m', 'text2triples.predict', '--run', dst, '--split', 'validation_aug',"
        f" '--beam_sizes', '{a.beams}', '--fp16'], check=True)\n"
        "    os.remove(os.path.join(dst, 'best.pt'))\n"))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "notebook.ipynb"), "w", encoding="utf-8") as fh:
        json.dump(nb, fh, ensure_ascii=False, indent=1)
    meta = {"id": f"{a.username}/nlp-text2triples-parta-eval-valaug", "title": "NLP Text2Triples partA eval valaug",
            "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [f"{a.username}/{SLUG[r]}" for r in a.runs],
            "model_sources": []}
    with open(os.path.join(a.out, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
