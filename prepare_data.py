"""Phase 1: clean the raw corpus, make a leakage-free 70/15/15 split, and compute vocabulary statistics.

Usage:
    python scripts/prepare_data.py --raw path/to/raw.csv --out data
Input columns: id (optional), English, Virac, Bagamanoc.
"""
import argparse, html, json, random, re, unicodedata
from collections import Counter
from pathlib import Path
import pandas as pd

COLS = ["English", "Virac", "Bagamanoc"]
SEED = 42


def clean_text(s):
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", " ", s)                       # strip HTML tags
    s = unicodedata.normalize("NFC", s)                   # standardise diacritics
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", s)      # zero-width characters
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^[.,;:!?]+\s*", "", s)                   # stray leading punctuation
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    if s and s[-1] not in ".?!":
        s += "."
    return s


def bagamanoc_rule(s):
    s = re.sub(r"\bUng\b", "Yung", s)
    return re.sub(r"\bung\b", "yung", s)


def tokens(s):
    return re.findall(r"\w+(?:[-']\w+)*", s.lower())


def norm_key(s):
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(a.raw, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = raw.copy()
    log = {"rows_loaded": len(df)}
    for c in COLS:
        df[c] = df[c].map(clean_text)
    df["Bagamanoc"] = df["Bagamanoc"].map(bagamanoc_rule)
    log["changed_after_cleaning"] = {c: int((df[c] != raw[c]).sum()) for c in COLS}
    df = df[(df[COLS] != "").all(axis=1)]
    before = len(df)
    df = df.drop_duplicates(subset=COLS).reset_index(drop=True)
    log["exact_duplicates_removed"] = before - len(df)
    for c in COLS:
        log[f"repeated_sentences_in_{c}"] = int(df[c].str.lower().duplicated().sum())
    df["id"] = range(1, len(df) + 1)
    df = df[["id"] + COLS]
    log["rows_after_cleaning"] = len(df)
    df.to_csv(out / "corpus_clean.csv", index=False, encoding="utf-8")

    # group-aware split: sentences that repeat in any column stay together
    parent = list(range(len(df)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    for c in COLS:
        seen = {}
        for i, k in enumerate(df[c].map(norm_key)):
            if k in seen:
                union(i, seen[k])
            else:
                seen[k] = i
    df["group"] = [find(i) for i in range(len(df))]
    groups = df.groupby("group").indices
    order = list(groups)
    random.Random(SEED).shuffle(order)
    N, count, split_of = len(df), 0, {}
    for g in order:
        split = "train" if count < 0.70 * N else ("val" if count < 0.85 * N else "test")
        for i in groups[g]:
            split_of[i] = split
        count += len(groups[g])
    df["split"] = [split_of[i] for i in range(N)]
    parts = {n: df[df.split == n].drop(columns=["group", "split"]) for n in ("train", "val", "test")}

    # leakage check
    for c in COLS:
        k = {n: set(p[c].map(norm_key)) for n, p in parts.items()}
        assert not (k["val"] & k["train"]) and not (k["test"] & k["train"]) and not (k["test"] & k["val"]), c
    ids = {n: set(p.id) for n, p in parts.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    print("Leakage check passed.")
    for n, p in parts.items():
        p.to_csv(out / f"{n}.csv", index=False, encoding="utf-8")
        p.to_json(out / f"{n}.jsonl", orient="records", lines=True, force_ascii=False)
        print(f"{n:5s}: {len(p):4d} rows ({len(p) / N:.1%})")

    # vocabulary statistics
    rows, vocab = [], {}
    for c in COLS:
        toks = [w for s in df[c] for w in tokens(s)]
        vocab[c] = set(toks)
        lens = df[c].map(lambda s: len(tokens(s)))
        hapax = sum(1 for w, n in Counter(toks).items() if n == 1)
        rows.append({"column": c, "tokens": len(toks), "types": len(vocab[c]),
                     "TTR": round(len(vocab[c]) / len(toks), 4),
                     "hapax_pct_of_types": round(100 * hapax / len(vocab[c]), 1),
                     "len_mean": round(lens.mean(), 2), "len_median": lens.median(), "len_max": lens.max()})
    pd.DataFrame(rows).set_index("column").to_csv(out / "vocab_stats.csv")
    for x, y in [("Virac", "Bagamanoc"), ("Virac", "English"), ("Bagamanoc", "English")]:
        inter = vocab[x] & vocab[y]
        print(f"Jaccard {x} vs {y}: {len(inter) / len(vocab[x] | vocab[y]):.4f}")
    for c in COLS:
        tr = {w for s in parts["train"][c] for w in tokens(s)}
        t = [w for s in parts["test"][c] for w in tokens(s)]
        print(f"OOV test vs train, {c}: {100 * sum(w not in tr for w in t) / len(t):.1f}%")
    report = {"cleaning_log": log, "split_sizes": {n: len(p) for n, p in parts.items()},
              "seed": SEED, "leakage_check": "passed"}
    (out / "phase1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
