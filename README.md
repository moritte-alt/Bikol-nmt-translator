# Low-Resource NMT for Catanduanes Bikol (Virac and Bagamanoc)

English <-> Virac (Southern) and English <-> Bagamanoc (Northern) Bikol. The base model is `facebook/nllb-200-distilled-600M`, fine-tuned with LoRA (one adapter, four directions) and served through a FastAPI service with a Bootstrap 5 web page.

Course project: CSTRACKC2 Data Mining capstone. Authors: Giselle S. Olino and Camille Fernandez.

## Results (held-out test set, 225 sentences per direction)

| System | BLEU | chrF++ | TER (lower is better) |
|---|---|---|---|
| Zero-shot NLLB-200 (mean of 4 directions) | 8.93 | 37.59 | 84.65 |
| LoRA fine-tuned (mean of 4 directions) | 42.99 | 66.05 | 39.46 |

Per-direction scores are in `results/eval_results.csv`, latency in `results/latency_table.csv` (mean 328 ms with beam 4 on a Colab T4, so the 300 ms target is not met on average), and the 50 hand-labelled errors in `results/error_analysis_labeled.csv`.

## Repository layout

```
main.py              FastAPI service (Phase 3): /api/v1/translate, /feedback, /health, /languages
translator.py        model loading, translation, confidence score
bikol_common.py      language codes and source-prompt format shared by all scripts
prepare_data.py      cleaning, leakage-free 70/15/15 split, vocabulary stats (Phase 1)
train.py             LoRA fine-tuning (Phase 2)
evaluate.py          BLEU / chrF++ / TER, latency table, error sample (Phase 4)
index.html           side-by-side web page
adapter_config.json, adapter_model.safetensors   trained LoRA adapter (about 9.5 MB)
data/                corpus and splits
results/             metric tables, latency table, error analysis
SOURCING_NOTES.txt   where the sentences came from and permissions
Bikol Phases 1-4_fixed.ipynb   full notebook code (Phases 1 to 4)
.github/workflows/static.yml   GitHub Pages demo (recorded examples only, no live model)
```

## Setup

Python 3.10 or newer. A GPU is recommended for training and evaluation.

### Google Colab (tested on a clean notebook, T4 GPU)

```
!git clone https://github.com/moritte-alt/Bikol-nmt-translator.git
%cd Bikol-nmt-translator
!pip install -q -r requirements.txt
```

### Local

```
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/Mac
pip install -r requirements.txt
```

##
