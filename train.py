# train.py : LoRA fine-tuning of NLLB-200 for English <-> Virac / Bagamanoc Bikol
import argparse, inspect, json, math, sys
from pathlib import Path
import pandas as pd
import torch
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback, set_seed)
from peft import LoraConfig, TaskType, get_peft_model

p = argparse.ArgumentParser()
p.add_argument("--project", default="bikol_nmt")
p.add_argument("--epochs", type=int, default=20)          # instructions: 15-30
p.add_argument("--rank", type=int, default=16)            # instructions: 8-16
p.add_argument("--alpha", type=int, default=32)           # instructions: 16-32
p.add_argument("--dropout", type=float, default=0.05)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max_len", type=int, default=128)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--dialect_pairs", action="store_true", help="also train Virac <-> Bagamanoc")
args = p.parse_args()

project = Path(args.project)
sys.path.insert(0, str(project))
from bikol_common import BASE_MODEL, DIALECT_COL, DIRECTIONS, DIALECT_PAIRS, NLLB_TOKEN, make_source

set_seed(args.seed)
directions = DIRECTIONS + (DIALECT_PAIRS if args.dialect_pairs else [])

train_df = pd.read_csv(project / "data" / "train.csv", dtype=str, keep_default_na=False)
val_df = pd.read_csv(project / "data" / "val.csv", dtype=str, keep_default_na=False)

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
for code in set(NLLB_TOKEN.values()):
    assert tok.convert_tokens_to_ids(code) != tok.unk_token_id, f"{code} not in tokenizer"


def build_rows(df):
    return [(s, t, a, b) for s, t in directions
            for a, b in zip(df[DIALECT_COL[s]], df[DIALECT_COL[t]])]


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.items = []
        for src, tgt, a, b in rows:
            tok.src_lang, tok.tgt_lang = NLLB_TOKEN[src], NLLB_TOKEN[tgt]
            enc = tok(make_source(a, tgt), text_target=b, max_length=args.max_len, truncation=True)
            self.items.append({"input_ids": enc["input_ids"],
                               "attention_mask": enc["attention_mask"],
                               "labels": enc["labels"]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


train_rows, val_rows = build_rows(train_df), build_rows(val_df)
train_ds, val_ds = PairDataset(train_rows), PairDataset(val_rows)
print(f"directions: {len(directions)} | train examples: {len(train_ds)} | validation examples: {len(val_ds)}")

model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                  target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.SEQ_2_SEQ_LM)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

steps_per_epoch = math.ceil(len(train_ds) / args.batch)
total_steps = steps_per_epoch * args.epochs
ckpt_dir = Path("/content/ckpt") if Path("/content").exists() else project / "checkpoints"

eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(Seq2SeqTrainingArguments.__init__).parameters else "evaluation_strategy"
targs = Seq2SeqTrainingArguments(
    output_dir=str(ckpt_dir),
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    learning_rate=args.lr,
    num_train_epochs=args.epochs,
    optim="adamw_torch",
    lr_scheduler_type="linear",
    warmup_steps=max(1, int(0.05 * total_steps)),
    weight_decay=0.01,
    save_strategy="epoch",
    logging_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=torch.cuda.is_available(),
    report_to="none",
    remove_unused_columns=False,
    seed=args.seed,
    **{eval_key: "epoch"},
)
trainer = Seq2SeqTrainer(
    model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tok, model=None, padding=True, label_pad_token_id=-100),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
)
trainer.train()

out = project / "outputs"
adapter_dir = out / "lora_adapter"
adapter_dir.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)
(out / "training_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
(out / "train_config.json").write_text(json.dumps(vars(args), indent=2))
print("best checkpoint:", trainer.state.best_model_checkpoint, "| best val loss:", trainer.state.best_metric)

# quick qualitative smoke test on validation sentences
model = trainer.model.eval()
step = max(1, len(val_rows) // 6)
for src, tgt, a, b in val_rows[::step][:6]:
    tok.src_lang = NLLB_TOKEN[src]
    enc = tok(make_source(a, tgt), return_tensors="pt").to(model.device)
    gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_TOKEN[tgt]),
                         num_beams=4, max_new_tokens=96)
    print(f"[{src} -> {tgt}]\n  src: {a}\n  ref: {b}\n  hyp: {tok.batch_decode(gen, skip_special_tokens=True)[0]}")
