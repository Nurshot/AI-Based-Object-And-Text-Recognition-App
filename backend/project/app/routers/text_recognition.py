from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlmodel.ext.asyncio.session import AsyncSession
from app.database import get_session
from app.models import Detection
from typing import List
import cv2
import numpy as np
from datetime import datetime
import os
import time
import pytesseract

router = APIRouter(
    prefix="/api/text-recognition",
    tags=["text-recognition"]
)

@router.post("/recognize")
async def recognize_text(
    file: UploadFile = File(...),
    language: str = "tur",
    session: AsyncSession = Depends(get_session)
):
    start_time = time.time()
    
    # Dosyayı kaydet
    file_location = f"uploads/texts/{file.filename}"
    os.makedirs(os.path.dirname(file_location), exist_ok=True)
    
    with open(file_location, "wb+") as file_object:
        file_object.write(await file.read())
    
    # OpenCV ile görüntüyü işle
    image = cv2.imread(file_location)
    if image is None:
        raise HTTPException(status_code=400, detail="Geçersiz görüntü dosyası")
    
    # Görüntü ön işleme
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # OCR işlemi
    try:
        text = pytesseract.image_to_string(thresh, lang=language)
        confidence = float(pytesseract.image_to_data(thresh, lang=language, output_type=pytesseract.Output.DICT)['conf'][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR işlemi başarısız: {str(e)}")
    
    # İşlem süresini hesapla
    processing_time = (time.time() - start_time) * 1000  # milisaniye cinsinden
    
    # Veritabanına kaydet
    detection = Detection(
        image_path=file_location,
        detected_objects=[],
        detected_text=text,
        confidence_score=confidence if confidence > 0 else 0,
        processing_time_ms=processing_time
    )
    
    session.add(detection)
    await session.commit()
    await session.refresh(detection)
    
    return {
        "text": text,
        "confidence_score": confidence if confidence > 0 else 0,
        "processing_time_ms": processing_time,
        "language": language
    } 