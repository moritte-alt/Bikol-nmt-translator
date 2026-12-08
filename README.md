# Low-Resource NMT for Catanduanes Bikol (Virac and Bagamanoc)

English <-> Virac (Southern) and English <-> Bagamanoc (Northern) Bikol. The base model is
`facebook/nllb-200-distilled-600M`, fine-tuned with LoRA (one adapter, four directions) and served
through a FastAPI service with a Bootstrap 5 web page.

Course project: CSTRACKC2 Data Mining capstone. Authors: Giselle S. Olino and Camille Fernandez.

## Results (held-out test set, 225 sentences per direction)

| System | BLEU | chrF++ | TER (lower is better) |
| --- | --- | --- | --- |
| Zero-shot NLLB-200 (mean of 4 directions) | 8.93 | 37.59 | 84.65 |
| LoRA fine-tuned (mean of 4 directions) | 42.99 | 66.05 | 39.46 |

Per-direction scores are in `results/eval_results.csv`, latency in `results/latency_table.csv`
(mean 328 ms with beam 4 on a Colab T4, so the 300 ms target is not met on average), and the 50
hand-labelled errors in `results/error_analysis_labeled.csv`.

## Repository layout

```
bikol_common.py           language codes and source-prompt format shared by all scripts
train.py                  LoRA fine-tuning (Phase 2)
scripts/prepare_data.py   cleaning, leakage-free 70/15/15 split, vocabulary stats (Phase 1)
scripts/evaluate.py       BLEU / chrF++ / TER, latency table, error sample (Phase 4)
app/translator.py         model loading, translation, confidence score
app/main.py               FastAPI service (Phase 3)
app/static/index.html     side-by-side web page
data/                     corpus and splits (see data/README.md)
outputs/lora_adapter/     trained LoRA adapter (about 9.5 MB)
results/                  evaluation tables
```

## Setup

Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/Mac
pip install -r requirements.txt
```

## Run the web app and API

The first start downloads the NLLB base model (about 2.4 GB) from Hugging Face.

```
cd app
python -m uvicorn main:app --port 8000
```

Open http://localhost:8000 (web page) or http://localhost:8000/docs (API).

```
POST /api/v1/translate
{"source_text": "...", "source_lang": "bcl_South", "target_lang": "eng_Latn"}
->
{"status": "success", "translated_text": "...", "confidence_score": 0.89, "inference_latency_ms": 142}
```

Language codes: `eng_Latn` (English), `bcl_South` (Virac), `bcl_North` (Bagamanoc).
Other endpoints: `POST /api/v1/feedback` (stores reports in `feedback.db`), `GET /api/v1/health`,
`GET /api/v1/languages`.

## Reproduce the training and evaluation

1. Data: `python scripts/prepare_data.py --raw <raw corpus csv> --out data`
2. Training (GPU recommended, about 20 epochs): `python train.py --project .`
   Settings: r = 16, alpha = 32, dropout 0.05, learning rate 3e-4, q_proj and v_proj, AdamW with linear
   decay and 5% warmup, batch size 16, early stopping with patience 5, seed 42.
3. Evaluation: `python scripts/evaluate.py`

## Method notes

- NLLB has no Bikol token, so both dialects use the Tagalog token `tgl_Latn`, and a tag such as
  `<2bcl_North>` or `<2bcl_South>` at the start of the source sentence selects the dialect.
- Data cleaning: Unicode NFC, HTML and zero-width characters removed, every sentence ends with a period,
  Bagamanoc `ung` -> `yung`, exact duplicates removed. The split keeps repeated sentences together so
  nothing is shared between train, validation and test.

## Limitations

- Small corpus (1,500 triples), narrow domain (mostly farming and rural life), one reference per sentence.
- Some Virac translations were written by team members who are not native speakers.
- No human evaluation. Mean latency is above the 300 ms target with beam 4.

## AI tool disclosure

See Section 7.2 of the project report.
