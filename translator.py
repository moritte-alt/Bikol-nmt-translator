# translator.py : loads NLLB-200 (+ optional LoRA adapter) and translates
import math, sys, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bikol_common import BASE_MODEL, NLLB_TOKEN, make_source


class Translator:
    def __init__(self, adapter_dir=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
        self.tagged = adapter_dir is not None
        if adapter_dir is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            model = model.merge_and_unload()          # merge LoRA into the base weights: no extra latency
        if self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()

    def _prep(self, texts, src, tgt, tag):
        self.tok.src_lang = NLLB_TOKEN[src]
        texts = [make_source(t, tgt) if tag else t for t in texts]
        return self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)

    @torch.inference_mode()
    def translate(self, text, src, tgt, num_beams=4, max_new_tokens=128, tag=None):
        tag = self.tagged if tag is None else tag
        enc = self._prep([text], src, tgt, tag)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(
            **enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(NLLB_TOKEN[tgt]),
            num_beams=num_beams, max_new_tokens=max_new_tokens,
            return_dict_in_generate=True, output_scores=True)
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000
        result = self.tok.batch_decode(out.sequences, skip_special_tokens=True)[0]
        scores = getattr(out, "sequences_scores", None)
        confidence = float(math.exp(scores[0])) if scores is not None else None
        return {"text": result, "confidence": confidence, "latency_ms": latency_ms,
                "n_src_tokens": int(enc["input_ids"].shape[1])}

    @torch.inference_mode()
    def translate_batch(self, texts, src, tgt, num_beams=4, max_new_tokens=128, batch_size=16, tag=None):
        tag = self.tagged if tag is None else tag
        results = []
        for i in range(0, len(texts), batch_size):
            enc = self._prep(texts[i:i + batch_size], src, tgt, tag)
            out = self.model.generate(
                **enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(NLLB_TOKEN[tgt]),
                num_beams=num_beams, max_new_tokens=max_new_tokens)
            results += self.tok.batch_decode(out, skip_special_tokens=True)
        return results
