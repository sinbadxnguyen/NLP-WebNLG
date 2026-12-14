"""Small CPU integration run. Never used to select a Kaggle model."""

import time
import random
import gc
from pathlib import Path
import torch
from transformers import set_seed
from peft import PeftModel
from model_b import MODEL, REV, tokenizer, base, trainable, encode, predict
from webnlg import load_split, save_lines, write, score

set_seed(42)
torch.set_num_threads(6)
start = time.monotonic()
out = Path("pilot_cpu")
out.mkdir(exist_ok=True)
tok = tokenizer()
model = trainable(base(cpu=True), pilot=True)
model.print_trainable_parameters()
rng = random.Random(42)
train = rng.sample([r for r in load_split("train") if len(r["triples"]) == 1], 96)
val = rng.sample([r for r in load_split("validation") if len(r["triples"]) == 1], 12)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=2e-4
)
history = []
model.train()
for step, row in enumerate(train, 1):
    item = encode(tok, row, True)
    optimizer.zero_grad()
    loss = model(**{k: torch.tensor([v]) for k, v in item.items()}).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    history.append(dict(step=step, id=row["id"], loss=loss.item()))
    print(history[-1], flush=True)
model.peft_config["default"].base_model_name_or_path = MODEL
model.peft_config["default"].revision = REV
model.save_pretrained(out / "adapter")
write(out / "loss.json", history)
del optimizer, model, loss
gc.collect()
original = base(cpu=True)
model = PeftModel.from_pretrained(original, out / "adapter")
for constrained in (False, True):
    name = "constrained" if constrained else "greedy"
    preds = list(predict(model, tok, val, 1, constrained, max_new=64))
    print(preds, flush=True)
    save_lines(out / (name + ".jsonl"), preds)
    write(out / (name + ".json"), score(val, preds))
write(
    out / "run.json",
    dict(
        model=MODEL,
        revision=REV,
        device="CPU BF16",
        seconds=time.monotonic() - start,
        layers=[24, 25, 26, 27],
        train=len(train),
        validation=len(val),
        seed=42,
        torch=torch.__version__,
    ),
)
