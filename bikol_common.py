# Shared constants for all phases (written by Phase 2)
BASE_MODEL = "facebook/nllb-200-distilled-600M"

# language code used in the API / notebooks -> column in the CSV files
DIALECT_COL = {"eng_Latn": "English", "bcl_South": "Virac", "bcl_North": "Bagamanoc"}
LANG_LABEL = {
    "eng_Latn": "English",
    "bcl_South": "Virac Bikol (Southern Catanduanes)",
    "bcl_North": "Bagamanoc Bikol (Northern Catanduanes)",
}

# language token handed to the NLLB tokenizer. Tagalog (tgl_Latn) is used as the
# closest NLLB-supported language for both Bikol dialects; a text tag in front of the
# source sentence tells the model which dialect to produce.
NLLB_TOKEN = {"eng_Latn": "eng_Latn", "bcl_South": "tgl_Latn", "bcl_North": "tgl_Latn"}

DIRECTIONS = [
    ("eng_Latn", "bcl_South"), ("bcl_South", "eng_Latn"),
    ("eng_Latn", "bcl_North"), ("bcl_North", "eng_Latn"),
]
DIALECT_PAIRS = [("bcl_South", "bcl_North"), ("bcl_North", "bcl_South")]


def make_source(text, tgt):
    return f"<2{tgt}> {text}"
