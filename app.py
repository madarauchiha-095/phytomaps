import base64
import io
import os
from collections import Counter

from flask import Flask, render_template, request
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

_MODEL_CACHE = {}


def default_model_path():
    candidates = [
        "models/best.pt",
        "runs/detect/train2/weights/best.pt",
        "runs/detect/train/weights/best.pt",
        "yolov8s.pt",
        "yolo26n.pt",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_model(model_path):
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = YOLO(model_path)
    return _MODEL_CACHE[model_path]


def image_to_base64(pil_image):
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return encoded


@app.route("/", methods=["GET", "POST"])
def index():
    result_image_b64 = None
    detections = []
    total_detections = 0
    error = None

    model_path = request.form.get("model_path", "").strip() or default_model_path()
    confidence = request.form.get("confidence", "0.25")

    if request.method == "POST":
        if not model_path or not os.path.exists(model_path):
            error = "Model file not found. Set a valid model path."
        elif "image" not in request.files or request.files["image"].filename == "":
            error = "Please choose an image file."
        else:
            file = request.files["image"]
            try:
                conf_value = float(confidence)
            except ValueError:
                conf_value = 0.25

            try:
                image = Image.open(file.stream).convert("RGB")
                model = load_model(model_path)
                result = model.predict(image, conf=conf_value, verbose=False)[0]

                class_names = result.names
                cls_ids = result.boxes.cls.tolist() if result.boxes is not None else []
                counts = Counter(int(i) for i in cls_ids)

                detections = [
                    {"label": class_names[k], "count": v}
                    for k, v in sorted(counts.items(), key=lambda x: class_names[x[0]])
                ]
                total_detections = sum(counts.values())

                plotted = result.plot()  # BGR ndarray
                plotted_rgb = Image.fromarray(plotted[:, :, ::-1])
                result_image_b64 = image_to_base64(plotted_rgb)
            except Exception as exc:
                error = f"Detection failed: {exc}"

    return render_template(
        "index.html",
        result_image_b64=result_image_b64,
        detections=detections,
        total_detections=total_detections,
        error=error,
        model_path=model_path or "",
        confidence=confidence,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
