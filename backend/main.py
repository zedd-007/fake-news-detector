import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

# Local: uses ../fake_news_model. Deployed: set MODEL_REPO to your Hugging Face model repo.
REPO = os.getenv("MODEL_REPO")
MODEL_DIR = Path(snapshot_download(REPO)) if REPO else Path(__file__).parent.parent / "fake_news_model"

tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.enable_truncation(max_length=256)   # same length as training

options = ort.SessionOptions()
options.intra_op_num_threads = 1              # small server
options.enable_cpu_mem_arena = False          # saves memory
session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), options,
                               providers=["CPUExecutionProvider"])

app = FastAPI(title="Fake News Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://fake-news-detector-khaki-ten.vercel.app",
        "https://fake-news-detector-git-main-zaid-11db.vercel.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Article(BaseModel):
    text: str = Field(min_length=100, max_length=20000)


def clean(text: str) -> str:
    # Same cleaning as training
    text = re.sub(r"[A-Z][A-Za-z ,./]{0,40}\(Reuters\)\s*-?", "", text)
    return re.sub(r"\breuters\b", "", text, flags=re.I).strip()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(article: Article):
    text = clean(article.text)
    if len(text) < 100:
        raise HTTPException(422, "Please paste at least 100 characters of article text.")
    enc = tokenizer.encode(text)
    inputs = {
        "input_ids": np.array([enc.ids], dtype=np.int64),
        "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
    }
    logits = session.run(None, inputs)[0][0]
    exp = np.exp(logits - logits.max())
    real, fake = (exp / exp.sum()).tolist()
    return {
        "label": "fake" if fake > real else "real",
        "fake_probability": round(fake, 4),
        "real_probability": round(real, 4),
    }