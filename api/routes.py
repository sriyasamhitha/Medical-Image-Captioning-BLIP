from fastapi import APIRouter, UploadFile, File
from PIL import Image
import io
from src.service import CaptionService

router = APIRouter()
service = CaptionService()

@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    caption = service.generate_caption(image)
    return {"caption": caption}
