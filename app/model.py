"""
Handles loading the trained YOLO model and running inference.
Keeping this separate from main.py means the model is loaded
ONCE at startup, not on every request.
"""

import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

logger = logging.getLogger("uvicorn.error")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best.pt"
CONFIDENCE_THRESHOLD = 0.25   
IOU_THRESHOLD = 0.45         

class YOLOModel:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(self, weights_path: Path):
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights_path}'. "
                "Place your trained .pt file there (see README)."
            )
        logger.info(f"Loading YOLO model from {weights_path} ...")
        self.model = YOLO(str(weights_path))
        logger.info("Model loaded successfully.")

    def predict_annotated_image(self, image_bytes: bytes) -> bytes:
        """
        Run inference on an image and return a JPEG-encoded
        annotated image (bounding boxes + labels drawn on it).
        """
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_np = np.array(image)

        results = self.model.predict(
            source=image_np,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        annotated_bgr = results[0].plot()

        annotated_rgb = annotated_bgr[:, :, ::-1]
        annotated_pil = Image.fromarray(annotated_rgb)

        buffer = io.BytesIO()
        annotated_pil.save(buffer, format="JPEG", quality=90)
        buffer.seek(0)
        return buffer.getvalue()


_model_instance: YOLOModel | None = None


def get_model() -> YOLOModel:
    """Lazily load and cache the model (used as a FastAPI dependency)."""
    global _model_instance
    if _model_instance is None:
        _model_instance = YOLOModel(MODEL_PATH)
    return _model_instance
