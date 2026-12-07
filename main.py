# main.py : FastAPI middleware for the Bikol NMT system
import os, sqlite3, sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from bikol_common import LANG_LABEL, NLLB_TOKEN
from translator import Translator

ADAPTER_DIR = Path(os.environ.get("ADAPTER_DIR", HERE.parent / "outputs" / "lora_adapter"))
DB_PATH = Path(os.environ.get("FEEDBACK_DB", HERE / "feedback.db"))
state = {}


def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source_lang TEXT, target_lang TEXT,
            source_text TEXT, model_output TEXT, suggested_translation TEXT, comment TEXT)""")


@asynccontextmanager
async def lifespan(app):
    init_db()
    state["translator"] = Translator(adapter_dir=ADAPTER_DIR if ADAPTER_DIR.exists() else None)
    state["adapter"] = ADAPTER_DIR.exists()
    yield
    state.clear()


app = FastAPI(title="Bikol NMT API", version="1.0", lifespan=lifespan)


class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=1000)
    source_lang: str
    target_lang: str


class FeedbackRequest(BaseModel):
    source_lang: str
    target_lang: str
    source_text: str
    model_output: str
    suggested_translation: str = ""
    comment: str = ""


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "adapter_loaded": state.get("adapter", False), "model_loaded": "translator" in state}


@app.get("/api/v1/languages")
def languages():
    return {"languages": [{"code": k, "label": v} for k, v in LANG_LABEL.items()]}


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    for code in (req.source_lang, req.target_lang):
        if code not in NLLB_TOKEN:
            raise HTTPException(status_code=400, detail=f"unsupported language code: {code}")
    if req.source_lang == req.target_lang:
        raise HTTPException(status_code=400, detail="source_lang and target_lang must differ")
    if "translator" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run the check/restart cell above the web page.")
    try:
        res = state["translator"].translate(req.source_text.strip(), req.source_lang, req.target_lang)
    except Exception as e:                      # show the real reason in the UI instead of a bare 500
        raise HTTPException(status_code=500, detail=f"translation failed: {type(e).__name__}: {e}")
    return {
        "status": "success",
        "translated_text": res["text"],
        "confidence_score": round(res["confidence"], 4) if res["confidence"] is not None else None,
        "inference_latency_ms": round(res["latency_ms"]),
    }


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            "INSERT INTO feedback (created_at, source_lang, target_lang, source_text, model_output, suggested_translation, comment) VALUES (?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), req.source_lang, req.target_lang, req.source_text,
             req.model_output, req.suggested_translation, req.comment))
    return {"status": "logged"}


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"status": "error", "detail": exc.detail})


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")
