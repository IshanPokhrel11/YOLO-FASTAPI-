import io
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.model import get_model

logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="YOLO Object Detection API",
    description="Upload an image and get back the image annotated with detections.",
    version="1.0.0",
)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@app.on_event("startup")
def load_model_on_startup():
    """Load the YOLO model once when the server starts, not per-request."""
    try:
        get_model()
    except FileNotFoundError as e:
        # Don't crash the whole app if weights aren't there yet -
        # the error will surface clearly when /predict/image is called.
        logger.warning(str(e))


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post(
    "/predict/image",
    responses={200: {"content": {"image/jpeg": {}}}},
    response_class=StreamingResponse,
)
async def predict_image(file: UploadFile = File(...)):
    """
    Upload an image, run YOLO inference, and get back the
    same image with bounding boxes + labels drawn on it.
    """
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. "
            f"Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        annotated_jpeg = model.predict_annotated_image(image_bytes)
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return StreamingResponse(io.BytesIO(annotated_jpeg), media_type="image/jpeg")
