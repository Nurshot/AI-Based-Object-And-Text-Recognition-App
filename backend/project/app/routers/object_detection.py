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

router = APIRouter(
    prefix="/api/object-detection",
    tags=["object-detection"]
)

@router.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session)
):
    start_time = time.time()
    
    # Dosyayı kaydet
    file_location = f"uploads/objects/{file.filename}"
    os.makedirs(os.path.dirname(file_location), exist_ok=True)
    
    with open(file_location, "wb+") as file_object:
        file_object.write(await file.read())
    
    # OpenCV ile görüntüyü işle
    image = cv2.imread(file_location)
    if image is None:
        raise HTTPException(status_code=400, detail="Geçersiz görüntü dosyası")
    
    # TODO: Burada YOLO veya başka bir nesne tanıma modeli entegre edilecek
    # Şimdilik örnek bir sonuç döndürüyoruz
    detected_objects = [
        {"label": "örnek_nesne", "bbox": [0, 0, 100, 100]}
    ]
    confidence_score = 0.95
    
    # İşlem süresini hesapla
    processing_time = (time.time() - start_time) * 1000  # milisaniye cinsinden
    
    # Veritabanına kaydet
    detection = Detection(
        image_path=file_location,
        detected_objects=detected_objects,
        detected_text=None,
        confidence_score=confidence_score,
        processing_time_ms=processing_time
    )
    
    session.add(detection)
    await session.commit()
    await session.refresh(detection)
    
    return {
        "detected_objects": detected_objects,
        "confidence_score": confidence_score,
        "processing_time_ms": processing_time
    }

@router.get("/history")
async def get_detection_history(
    session: AsyncSession = Depends(get_session),
    skip: int = 0,
    limit: int = 10
):
    query = select(ObjectDetection).where(
        ObjectDetection.user_id == current_user.id
    ).offset(skip).limit(limit)
    
    result = await session.execute(query)
    detections = result.scalars().all()
    
    return detections 