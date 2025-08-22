from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlmodel.ext.asyncio.session import AsyncSession
from app.database import get_session, init_db
from app.models import Detection
import cv2
import numpy as np
import os
import time
import pytesseract
import logging
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from PIL import Image
import torch
from contextlib import asynccontextmanager
import functools
import io

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("uvicorn")

# Global model değişkenleri
blip_processor = None
blip_model = None
tr_tokenizer = None
tr_translator = None
device = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global blip_processor, blip_model, tr_tokenizer, tr_translator, device
    
    logger.info("Modeller yükleniyor...")
    
    # Model optimizasyonları
    torch.backends.cudnn.benchmark = True
    
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large", use_fast=True)
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
    
    # Helsinki modeli (daha iyi Türkçe)
    tr_model = "Helsinki-NLP/opus-mt-tc-big-en-tr"
    tr_tokenizer = AutoTokenizer.from_pretrained(tr_model)
    tr_translator = AutoModelForSeq2SeqLM.from_pretrained(tr_model)
    
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    
    # Model optimizasyonları
    if device != "cpu":
        blip_model.to(device)
        tr_translator.to(device)
        
        # Half-precision için optimize et
        if device == "cuda":
            blip_model.half()
            tr_translator.half()
    
    logger.info(f"Modeller yüklendi. Kullanılan cihaz: {device}")
    await init_db()
    
    yield
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Önbellekleme için decorator
def cache_result(func):
    cache = {}
    
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        # File içeriğini hash'le
        if 'file' in kwargs:
            file = kwargs['file']
            content = await file.read()
            file_hash = hash(content)
            await file.seek(0)  # Dosya pozisyonunu sıfırla
            
            if file_hash in cache:
                return cache[file_hash]
            
            result = await func(*args, **kwargs)
            cache[file_hash] = result
            
            # Cache boyutunu kontrol et
            if len(cache) > 100:  # En fazla 100 sonuç önbellekte tutulsun
                cache.pop(next(iter(cache)))
                
            return result
        return await func(*args, **kwargs)
    
    return wrapper

@app.post("/api/analyze")
@cache_result
async def analyze_image(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session)
):
    start_time = time.time()
    
    try:
        # Dosyayı bellekte işle
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # BLIP ile görüntü analizi
        inputs = blip_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.inference_mode():  # no_grad yerine daha hızlı
            out = blip_model.generate(**inputs, max_length=50)  # max_length sınırlaması
        english_caption = blip_processor.decode(out[0], skip_special_tokens=True)
        
        # Anlamsız kelimeleri temizle
        def clean_caption(text):
            # Anlamsız kelimeleri kaldır
            nonsense_words = ['arafed', 'afed', 'aafed', 'arafed']
            words = text.split()
            cleaned_words = [word for word in words if word.lower() not in nonsense_words]
            return ' '.join(cleaned_words)
        
        english_caption = clean_caption(english_caption)
        
        # Helsinki modeli ile Türkçeye çevir
        tokens = tr_tokenizer(english_caption, return_tensors="pt", padding=True, truncation=True, max_length=512)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        
        with torch.inference_mode():
            translated = tr_translator.generate(**tokens, max_length=50, num_beams=4, early_stopping=True)
        turkish_caption = tr_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        # Debug için İngilizce ve Türkçe çıktıları logla
        logger.info(f"İngilizce açıklama: {english_caption}")
        logger.info(f"Türkçe çeviri: {turkish_caption}")
        
        # OCR işlemi için görüntüyü hazırla
        nparr = np.frombuffer(contents, np.uint8)
        cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # OCR işlemi
        ocr_text = pytesseract.image_to_string(thresh, lang="tur", config='--oem 1 --psm 3')
        
        # İşlem süresini hesapla
        processing_time = (time.time() - start_time) * 1000
        
        # Sonuçları veritabanına kaydet
        file_location = f"uploads/{file.filename}"
        os.makedirs("uploads", exist_ok=True)
        with open(file_location, "wb") as f:
            await file.seek(0)
            f.write(await file.read())
            
        detection = Detection(
            image_path=file_location,
            detected_objects=[{"description": turkish_caption}],
            detected_text=ocr_text,
            confidence_score=0.95,
            processing_time_ms=processing_time
        )
        
        session.add(detection)
        await session.commit()
        await session.refresh(detection)
        
        return {
            "scene_description": {
                "en": english_caption,
                "tr": turkish_caption
            },
            "detected_text": ocr_text,
            "processing_time_ms": processing_time
        }
        
    except Exception as e:
        logger.error(f"Hata: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        await file.close()

@app.get("/ping")
async def pong():
    return {"ping": "pong!"}

@app.get("/")
def read_root():
    return {"Hello": "World"}


