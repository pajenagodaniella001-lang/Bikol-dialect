from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import nest_asyncio
import os

app = FastAPI(
    title="Bikol Translation API",
    version="1.0.0",
    description="English to Bato and Caramoran translation API"
)

class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=2000)
    source_lang: str = "eng_Latn"
    target_lang: str = Field(...)

class TranslateResponse(BaseModel):
    status: str
    translated_text: str
    confidence_score: Optional[float] = None
    inference_latency_ms: float

class FeedbackRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=2000)
    source_lang: str = "eng_Latn"
    target_lang: str
    translated_text: str
    feedback: str = Field(..., description="inaccurate or accurate")
    comment: Optional[str] = ""

@app.get("/")
def root():
    website_file = "/content/bikol_translation_website/index.html"
    if not os.path.exists(website_file):
        raise HTTPException(
            status_code=404,
            detail="Frontend file not found. Run the website HTML creation cell first."
        )
    return FileResponse(website_file, media_type="text/html")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/api/v1/translate", response_model=TranslateResponse)
def translate_endpoint(payload: TranslateRequest):
    if payload.source_lang != "eng_Latn":
        raise HTTPException(
            status_code=400,
            detail="This Phase 2 model currently supports English source text only."
        )
    if payload.target_lang not in ("bcl_Bato", "bcl_Caramoran"):
        raise HTTPException(
            status_code=400,
            detail="target_lang must be bcl_Bato or bcl_Caramoran"
        )
    try:
        result = translate_text(payload.source_text, payload.target_lang)
        return {
            "status": "success",
            "translated_text": result["translated_text"],
            "confidence_score": result["confidence_score"],
            "inference_latency_ms": result["inference_latency_ms"]
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation error: {str(e)}")

@app.post("/api/v1/feedback")
def feedback_endpoint(payload: FeedbackRequest):
    if payload.feedback not in ("accurate", "inaccurate"):
        raise HTTPException(status_code=400, detail="feedback must be accurate or inaccurate")
    if payload.target_lang not in ("bcl_Bato", "bcl_Caramoran"):
        raise HTTPException(status_code=400, detail="Unsupported target_lang")
    feedback_id = save_feedback(
        payload.source_text, payload.source_lang, payload.target_lang,
        payload.translated_text, payload.feedback, payload.comment or ""
    )
    return {"status": "success", "feedback_id": feedback_id}
