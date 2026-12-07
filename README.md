# data/

Put the files that were used for training and evaluation here (they are produced by `scripts/prepare_data.py`):

| File | What it is |
| --- | --- |
| corpus_clean.csv | cleaned corpus, 1,500 aligned triples (id, English, Virac, Bagamanoc) |
| train.csv, val.csv, test.csv | 70/15/15 split (1,050 / 225 / 225 rows), seed 42, no sentence shared between splits |
| *.jsonl | the same splits as JSON lines |
| vocab_stats.csv | vocabulary statistics |
| phase1_report.json | cleaning log and split sizes |
| SOURCING_NOTES.txt | how the sentences were obtained and translated |

Regenerate them with:

```
python scripts/prepare_data.py --raw path/to/raw_corpus.csv --out data
```

IMPORTANT: use the same raw file and the same split that the submitted adapter was trained and tested on. Running the script on a different version of the corpus gives a different split, and the scores in `results/` then no longer match.
