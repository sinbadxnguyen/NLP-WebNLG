# NLP-WebNLG · Text-to-Triples on WebNLG+ 2020

Given an English text, extract the set of facts it states as `[subject, predicate, object]` triples:

```
"Alan Shepard was born in New Hampshire and died in California."
→ (Alan_Shepard, birthPlace, New_Hampshire)
  (Alan_Shepard, deathPlace, California)
```

We build two models and compare them on the same test set:

| Folder | Part | What it contains |
|---|---|---|
| [Task_A](Task_A/) | A | Transformer encoder–decoder written from scratch in PyTorch (final config `aug_uscore`, beam 3) |
| [Task_B](Task_B/) | B | Qwen2.5-1.5B-Instruct fine-tuned with QLoRA (final config B2) |
| [Task_C](Task_C/) | C | Shared strict scorer, A vs B comparison, error analysis and knowledge graph |

Each folder has its own README, requirements and report draft.

## Results (test set, 1,779 texts, strict scoring)

| Model | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Malformed |
|---|---|---|---|---|---|---|
| A · Transformer from scratch | 0.254 | 0.249 | 0.251 | 0.218 | 0.058 | 0.8% |
| B · Qwen2.5-1.5B + QLoRA | 0.450 | 0.485 | **0.467** | **0.475** | **0.291** | 1.7% |

On domains seen in training, micro F1 is 0.437 for A and 0.681 for B. On the three domains absent from training (Film, MusicalWork, Scientist), it is 0.006 for A and 0.186 for B. Breakdowns and error analysis are in [Task_C/results/comparison.md](Task_C/results/comparison.md).

**Scoring rule.** Predictions are joined to gold by id. A triple counts only if subject, predicate and object all match exactly. Per text, triples form a set: order is ignored and duplicates count once. Malformed output counts as an empty prediction, and the text is still scored. See [Task_C/README.md](Task_C/README.md).

## Data

The English WebNLG+ 2020 data in its [GEM release](https://huggingface.co/datasets/GEM/web_nlg), reversed from data-to-text into text-to-triples. Train uses all 35,426 verbalisations; validation (1,667) and test (1,779) use the first verbalisation of each entry. Test contains three domains that never occur in training (813 texts). Both models and the scorer use the same ids (`web_nlg_en-<split>-<i>`), texts and triples.

## Quick start

Python is set up separately in each folder: run commands from inside it, with its own virtual environment and `requirements.txt`.

**A · try the trained model** (the checkpoint is on Kaggle, not in git):

```bash
cd Task_A
pip install -r requirements.txt kaggle   # Kaggle API token in ~/.kaggle/access_token
kaggle datasets download yonko2503/nlp-text2triples-task-a-checkpoint -p checkpoints/aug_uscore --unzip
python demo.py "Alan Shepard was born in New Hampshire and died in California."
```

**B · try the trained adapter.** Download the [B2 adapter from Kaggle](https://www.kaggle.com/datasets/nguyenpham126/nlp-webnlg-task-b-qwen-lora-adapter) into `Task_B/adapter/`, then:

```bash
cd Task_B
pip install -r requirements.txt
python demo.py "The leader of Aarhus is Jacob Bundsgaard." --adapter adapter
```

B needs PyTorch with CUDA 12.6 installed first; Windows steps and a CPU option are in [Task_B/README.md](Task_B/README.md).

**C · re-score both models and rebuild the knowledge graph** (no GPU needed):

```bash
cd Task_C
pip install -r requirements.txt
python score_models.py
python build_knowledge_graph.py
python -m pytest
```

Training from scratch is described in [Task_A/README.md](Task_A/README.md) and [Task_B/README.md](Task_B/README.md); both were trained on a Kaggle Tesla T4.

## Report drafts

| Part | Draft | Covers |
|---|---|---|
| A | [Task_A/report/partA_report.md](Task_A/report/partA_report.md) | Transformer architecture, improvements, experiments, error analysis |
| B | [Task_B/results/part_B.md](Task_B/results/part_B.md) | Data preparation, QLoRA setup, results, error analysis |
| C | [Task_C/report/partC_report.md](Task_C/report/partC_report.md) | Data and task, evaluation protocol, A vs B comparison, knowledge graph |

## Working on the repo

1. Create a branch from an up-to-date `main`, e.g. `git switch -c feature/task-a`.
2. Change only your own folder, then from the repo root:
   ```bash
   git add Task_A/
   git diff --cached --stat
   git commit -m "..."
   git push -u origin feature/task-a
   ```
3. Open a pull request into `main`.

Use your folder and branch names for B or C. Files such as `README.md`, `requirements.txt` and `demo.py` exist in several folders with different content. Checkpoints, adapters and other large files are shared on Kaggle, not committed.

## Credits

- WebNLG+ 2020 (Gardent et al.; Castro Ferreira et al.), GEM release (GEM Consortium), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Qwen Team); QLoRA ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)).
- Transformer architecture: Vaswani et al., 2017.
