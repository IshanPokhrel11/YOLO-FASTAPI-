# YOLO + FastAPI

Serves a trained Ultralytics YOLO (v8/v11) model behind a FastAPI endpoint.
Upload an image, get back the same image with detections drawn on it.

## 1. Add your trained weights

Place your trained `.pt` file here, named `best.pt`:

```
models/best.pt
```

(If your file has a different name, update `MODEL_PATH` in `app/model.py`.)

## 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## 4. Try it out

Interactive docs: http://localhost:8000/docs

Or with curl:

```bash
curl -X POST "http://localhost:8000/predict/image" \
  -F "file=@/path/to/your/image.jpg" \
  --output annotated_result.jpg
```

## Project structure

```
yolo-fastapi/
├── app/
│   ├── __init__.py
│   ├── main.py       # FastAPI app & /predict/image endpoint
│   └── model.py       # Model loading + inference logic
├── models/
│   └── best.pt        # <-- put your trained weights here
├── requirements.txt
└── README.md
```

## Notes / things you may want to tweak

- **Confidence / IoU thresholds**: set in `app/model.py` (`CONFIDENCE_THRESHOLD`, `IOU_THRESHOLD`).
- **Model reload without restart**: currently the model loads once at startup and is cached (singleton). If you retrain and swap `best.pt`, restart the server to pick it up.
- **GPU usage**: Ultralytics auto-detects CUDA if available. No code change needed — just make sure `torch` with CUDA support is installed in your environment.
- **Also want raw JSON detections** (boxes/classes/scores) instead of, or alongside, the annotated image? Say the word and I'll add a `/predict` endpoint for that.
- **Production**: run behind Gunicorn + Uvicorn workers, e.g.
  `gunicorn app.main:app -w 2 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000`
