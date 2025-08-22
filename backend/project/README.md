# Görme Engelliler için Yapay Zeka Destekli Obje ve Metin Tanıma API'si

Bu proje, görme engelli bireyler için geliştirilmiş bir mobil uygulamanın backend API'sini içerir. API, gönderilen görüntülerdeki nesneleri ve metinleri tespit ederek JSON formatında döndürür.

## Kurulum

1. Python 3.8 veya üzeri sürümü yükleyin
2. Tesseract OCR'ı yükleyin:
   ```bash
   # macOS
   brew install tesseract
   brew install tesseract-lang

   # Ubuntu
   sudo apt-get install tesseract-ocr
   sudo apt-get install tesseract-ocr-tur
   ```

3. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

## Çalıştırma

```bash
uvicorn app.main:app --reload
```

API varsayılan olarak http://localhost:8000 adresinde çalışacaktır.

## API Endpoint'leri

### POST /api/analyze
Görüntü analizi için kullanılan endpoint.

**İstek:**
- Multipart form data
- "file" alanında görüntü dosyası

**Yanıt:**
```json
{
    "id": 1,
    "detected_objects": [
        {
            "label": "nesne_adı",
            "confidence": 0.95
        }
    ],
    "detected_text": "tespit edilen metin",
    "processing_time_ms": 123.45
}
```

## Geliştirme Notları

- Nesne tespiti için şu an örnek veriler döndürülmektedir. YOLO veya başka bir nesne tanıma modeli entegre edilecektir.
- OCR işlemleri için Tesseract kullanılmaktadır.
- Görüntüler "uploads" klasöründe saklanmaktadır. 