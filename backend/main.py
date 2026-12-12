"""FastAPI backend for AI Plant Doctor (YOLOv8 leaf disease detection + Gemini 2.0 Flash)."""

import base64
import json
import os
from io import BytesIO
from typing import Optional

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

CLASS_NAMES = ["Leaf Spot", "Powdery Mildew", "Rust", "Blight", "Healthy"]
MODEL_PATH = os.path.join(BASE_DIR, "model.pt")
INFO_PATH = os.path.join(BASE_DIR, "disease_info.json")

with open(INFO_PATH, "r", encoding="utf-8") as f:
    DISEASE_INFO = json.load(f)

model = YOLO(MODEL_PATH)

app = FastAPI(title="AI Plant Doctor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "AI Plant Doctor API Running"}


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASS_NAMES, "model": "YOLOv8"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    try:
        image = Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    results = model.predict(image, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return {"detected": False, "prediction": None, "confidence": 0.0}

    best_idx = int(boxes.conf.argmax())
    cls_id = int(boxes.cls[best_idx].item())
    confidence = round(float(boxes.conf[best_idx].item()) * 100, 2)
    class_name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"Class {cls_id}"
    xyxy = [round(float(v), 2) for v in boxes.xyxy[best_idx].tolist()]

    annotated_bgr = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    buf = BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="JPEG", quality=90)
    annotated_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "detected": True,
        "prediction": class_name,
        "confidence": confidence,
        "bbox": xyxy,
        "info": DISEASE_INFO.get(class_name),
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
    }


@app.post("/chat")
async def chat(message: str = Form(...), context: Optional[str] = Form(None), api_key: Optional[str] = Form(None)):
    key = (api_key or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="GOOGLE_API_KEY is required.")
    prompt = f"{context}\n\nUser question: {message}" if context else message
    client = genai.Client(api_key=key)
    resp = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.7, max_output_tokens=1024),
    )
    return {"reply": resp.text}
