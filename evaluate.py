"""Phase 4: BLEU / chrF++ / TER for zero-shot NLLB vs the fine-tuned LoRA adapter, latency table, error sample.

Usage (from the repository root, with a GPU for speed):
    python scripts/evaluate.py
Writes results/eval_results.csv, results/latency_table.csv and results/error_analysis.csv.
"""
import gc, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch
from sacrebleu.metrics import BLEU, CHRF, TER

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bikol_common import DIALECT_COL, DIRECTIONS
from translator import Translator

_trained = ROOT / "outputs" / "lora_adapter"
ADAPTER = _trained if _trained.exists() else ROOT
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
test = pd.read_csv(ROOT / "data" / "test.csv", dtype=str, keep_default_na=False)
print("test sentences:", len(test), "| directions:", len(DIRECTIONS))


def run_system(name, translator, tag):
    rows, hyps = [], {}
    for src, tgt in DIRECTIONS:
        srcs = test[DIALECT_COL[src]].tolist()
        refs = test[DIALECT_COL[tgt]].tolist()
        hyp = translator.translate_batch(srcs, src, tgt, tag=tag, batch_size=16)
        hyps[(src, tgt)] = hyp
        rows.append({"system": name, "direction": f"{src} -> {tgt}",
                     "BLEU": BLEU().corpus_score(hyp, [refs]).score,
                     "chrF++": CHRF(word_order=2).corpus_score(hyp, [refs]).score,
                     "TER": TER().corpus_score(hyp, [refs]).score})
    return pd.DataFrame(rows), hyps


base_tr = Translator(adapter_dir=None)
res_base, _ = run_system("zero-shot NLLB", base_tr, tag=False)
del base_tr; gc.collect(); torch.cuda.empty_cache()
ft_tr = Translator(adapter_dir=ADAPTER)
res_ft, hyp_ft = run_system("LoRA fine-tuned", ft_tr, tag=True)

results = pd.concat([res_base, res_ft], ignore_index=True)
mean_rows = results.groupby("system")[["BLEU", "chrF++", "TER"]].mean().reset_index()
mean_rows["direction"] = "ALL (mean)"
results = pd.concat([results, mean_rows], ignore_index=True).round(2)
results.to_csv(RESULTS / "eval_results.csv", index=False)
print(results.pivot(index="direction", columns="system", values=["BLEU", "chrF++", "TER"]))

# latency: one sentence at a time, after a warm-up
for s in test["English"].iloc[:3]:
    ft_tr.translate(s, "eng_Latn", "bcl_North")
rows = []
for src, tgt in [("eng_Latn", "bcl_North"), ("bcl_North", "eng_Latn")]:
    for s in test[DIALECT_COL[src]].iloc[:100]:
        beam = ft_tr.translate(s, src, tgt, num_beams=4)
        greedy = ft_tr.translate(s, src, tgt, num_beams=1)
        rows.append({"n_tokens": beam["n_src_tokens"], "beam4_ms": beam["latency_ms"], "greedy_ms": greedy["latency_ms"]})
lat = pd.DataFrame(rows)
lat["length_bin"] = pd.qcut(lat["n_tokens"], 4, duplicates="drop")
table = lat.groupby("length_bin", observed=True).agg(
    sentences=("n_tokens", "size"), mean_beam4_ms=("beam4_ms", "mean"),
    p95_beam4_ms=("beam4_ms", lambda x: np.percentile(x, 95)), mean_greedy_ms=("greedy_ms", "mean")).round(1)
table.to_csv(RESULTS / "latency_table.csv")
print(table)
print(f"overall mean (beam 4): {lat.beam4_ms.mean():.0f} ms | target < 300 ms: {'met' if lat.beam4_ms.mean() < 300 else 'not met'}")


# error sample: the 50 lowest sentence-level chrF++ scores; categories must be labelled by hand
def tokens(s):
    return re.findall(r"\w+(?:[-']\w+)*", s.lower())


chrf = CHRF(word_order=2)
recs = []
for (src_l, tgt_l), hyp in hyp_ft.items():
    for i, h in enumerate(hyp):
        s, ref = test[DIALECT_COL[src_l]].iloc[i], test[DIALECT_COL[tgt_l]].iloc[i]
        recs.append({"direction": f"{src_l} -> {tgt_l}", "source": s, "reference": ref, "hypothesis": h,
                     "sentence_chrF++": round(chrf.sentence_score(h, [ref]).score, 1), "manual_category": ""})
errs = pd.DataFrame(recs).sort_values("sentence_chrF++").head(50).reset_index(drop=True)
errs.to_csv(RESULTS / "error_analysis.csv", index=False, encoding="utf-8-sig")
print("wrote results/error_analysis.csv (label manual_category by hand)")
