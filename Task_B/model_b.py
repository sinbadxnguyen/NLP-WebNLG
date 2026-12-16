import os
from functools import lru_cache

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)
from webnlg import dump, parse

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SOURCE = os.getenv("B_MODEL_DIR", MODEL)
SYSTEM = (
    "Extract all factual WebNLG triples from the text. Return only a JSON array of "
    "[subject, predicate, object] arrays of strings. Use WebNLG relation names and "
    "underscores in entity names. Do not explain or invent facts."
)
LIMIT = 512


def tokenizer():
    return AutoTokenizer.from_pretrained(SOURCE, revision=REV)


def prompt(tok, text):
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=text)]
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def encode(tok, row, canonical):
    prefix = prompt(tok, row["text"])
    triples = sorted(row["triples"]) if canonical else row["triples"]
    answer = tok.encode(dump(triples), add_special_tokens=False) + [tok.eos_token_id]
    ids = prefix + answer
    if len(ids) > LIMIT:
        raise ValueError(f"{row['id']} needs {len(ids)} tokens")
    return dict(
        input_ids=ids,
        labels=[-100] * len(prefix) + answer,
        attention_mask=[1] * len(ids),
    )


def base(cpu=False):
    if cpu:
        return AutoModelForCausalLM.from_pretrained(
            SOURCE, revision=REV, torch_dtype=torch.bfloat16
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Enable GPU or install the CUDA build of torch."
        )
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        SOURCE,
        revision=REV,
        device_map={"": 0},
        quantization_config=quant,
        torch_dtype=dtype,
    )


def trainable(model, pilot=False, checkpoint=False):
    if not pilot:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=checkpoint,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # PEFT upcasts frozen weights. Keep the frozen embedding/head in the GPU compute dtype.
        if next(model.parameters()).is_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model.get_input_embeddings().to(dtype=dtype)
            model.get_output_embeddings().to(dtype=dtype)
    model.config.use_cache = False
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        layers_to_transform=list(range(24, 28)) if pilot else None,
    )
    return get_peft_model(model, config)


@lru_cache(maxsize=1)
def token_data(tok):
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
    )

    return build_token_enforcer_tokenizer_data(tok)


def constraint(tok):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    schema = {
        "type": "array",
        "items": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {"type": "string", "minLength": 1},
        },
    }
    return build_transformers_prefix_allowed_tokens_fn(
        token_data(tok), JsonSchemaParser(schema)
    )


@torch.inference_mode()
def predict(model, tok, rows, batch, constrained=False, max_new=384):
    cfg = GenerationConfig(
        max_new_tokens=max_new,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(rows), batch):
            group = rows[start : start + batch]
            prompts = [prompt(tok, r["text"]) for r in group]
            width = max(map(len, prompts))
            ids = torch.tensor(
                [[tok.pad_token_id] * (width - len(p)) + p for p in prompts],
                device=model.device,
            )
            mask = torch.tensor(
                [[0] * (width - len(p)) + [1] * len(p) for p in prompts],
                device=model.device,
            )
            output = model.generate(
                ids,
                attention_mask=mask,
                generation_config=cfg,
                prefix_allowed_tokens_fn=constraint(tok) if constrained else None,
            )
            for row, seq in zip(group, output[:, width:].cpu().tolist()):
                raw = tok.decode(seq, skip_special_tokens=True)
                parsed = parse(raw)
                yield dict(
                    id=row["id"],
                    raw_output=raw,
                    predictions=parsed or [],
                    parse_ok=parsed is not None,
                )
    finally:
        model.train(was_training)
