import io
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

# Configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
ONNX_MODEL_PATH = Path(
    os.environ.get("ONNX_MODEL_PATH", MODEL_DIR / "cats_vs_dogs_mobilenetv2.onnx")
)
KERAS_MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", MODEL_DIR / "cats_vs_dogs_mobilenetv2.keras")
)
IMG_SIZE = (224, 224)
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
CLASS_NAMES = ["Cat", "Dog"]  # 0 -> Cat, 1 -> Dog

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES

# Configure CORS (comma-separated origins in CORS_ORIGINS, or '*' by default)
raw_origins = os.environ.get("CORS_ORIGINS", "*").strip()
cors_origins = (
    "*"
    if raw_origins == "*"
    else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
)
CORS(app, resources={r"/*": {"origins": cors_origins}})

# Inference state loaded once at startup
ort_session = None
ort_input_name = None
keras_model = None
active_engine = None  # "onnx" | "keras" | None
model_load_error = None


def load_trained_model():
    """
    Load ONNX Runtime CPU session as primary engine when available,
    falling back to the Keras model if ONNX is missing or fails to load.
    """
    global ort_session, ort_input_name, keras_model, active_engine, model_load_error

    ort_session = None
    ort_input_name = None
    keras_model = None
    active_engine = None
    model_load_error = None

    if ONNX_MODEL_PATH.exists():
        try:
            ort_session = ort.InferenceSession(
                str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
            )
            ort_input_name = ort_session.get_inputs()[0].name
            active_engine = "onnx"
            app.logger.info(f"Loaded ONNX model from {ONNX_MODEL_PATH}")
        except Exception as exc:
            app.logger.warning(f"Failed to load ONNX model, trying Keras fallback: {exc}")
            ort_session = None
            ort_input_name = None

    if KERAS_MODEL_PATH.exists():
        try:
            keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
            if active_engine is None:
                active_engine = "keras"
            app.logger.info(f"Loaded Keras model from {KERAS_MODEL_PATH}")
        except Exception as exc:
            if active_engine is None:
                model_load_error = f"Failed to load Keras model: {exc}"
                app.logger.error(model_load_error)

    if active_engine is None and model_load_error is None:
        model_load_error = (
            f"No trained model found at '{ONNX_MODEL_PATH}' or '{KERAS_MODEL_PATH}'. "
            "Train and place cats_vs_dogs_mobilenetv2.keras in backend/model/ first."
        )
        app.logger.warning(model_load_error)


load_trained_model()


def allowed_file(filename: str) -> bool:
    """Check if the filename has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes, convert to RGB, resize to 224x224,
    and return a float32 batch tensor ready for the MobileNetV2 model.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.verify()
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb_img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb_img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def run_inference(input_tensor: np.ndarray):
    """Run inference using ONNX Runtime CPU, with Keras fallback."""
    if ort_session is not None and ort_input_name is not None:
        try:
            prob_dog = float(ort_session.run(None, {ort_input_name: input_tensor})[0][0][0])
            return prob_dog, "onnx"
        except Exception as exc:
            if keras_model is None:
                raise
            app.logger.warning(f"ONNX inference failed, falling back to Keras: {exc}")

    if keras_model is not None:
        prob_dog = float(keras_model.predict(input_tensor, verbose=0)[0][0])
        return prob_dog, "keras"

    raise RuntimeError("No inference engine is available.")


@app.errorhandler(413)
def file_too_large(_error):
    return (
        jsonify({"error": "File is too large. Maximum allowed size is 10 MB."}),
        413,
    )


@app.route("/", methods=["GET"])
def index():
    """Root endpoint with basic API info."""
    return jsonify(
        {
            "name": "Cats vs Dogs Classification API",
            "model_loaded": active_engine is not None,
            "inference_backend": active_engine,
            "endpoints": {
                "health": "GET /health",
                "predict": "POST /predict",
            },
        }
    )


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint to verify backend and model status."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": active_engine is not None,
            "inference_backend": active_engine,
            "message": "Cats vs Dogs API is running",
        }
    )


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    """Classify an uploaded image as Cat or Dog."""
    if active_engine is None:
        return (
            jsonify(
                {
                    "error": model_load_error
                    or "Classification model is not loaded on the server."
                }
            ),
            503,
        )

    uploaded_file = request.files.get("image") or request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return (
            jsonify(
                {
                    "error": "No image file provided. Please upload a PNG, JPG, or WEBP image."
                }
            ),
            400,
        )

    if not allowed_file(uploaded_file.filename):
        return (
            jsonify(
                {
                    "error": "Unsupported file type. Allowed formats: PNG, JPG, JPEG, WEBP."
                }
            ),
            400,
        )

    image_bytes = uploaded_file.read()
    if not image_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        return (
            jsonify({"error": "File is too large. Maximum allowed size is 10 MB."}),
            413,
        )

    try:
        input_tensor = preprocess_image(image_bytes)
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            jsonify(
                {
                    "error": "Invalid or corrupted image file. Please upload a valid image."
                }
            ),
            400,
        )

    try:
        prob_dog, engine_used = run_inference(input_tensor)
        if prob_dog >= 0.5:
            predicted_class = CLASS_NAMES[1]  # Dog
            confidence = prob_dog * 100.0
        else:
            predicted_class = CLASS_NAMES[0]  # Cat
            confidence = (1.0 - prob_dog) * 100.0

        return jsonify(
            {
                "prediction": predicted_class,
                "confidence": round(confidence, 2),
                "engine": engine_used,
            }
        )
    except Exception as exc:
        app.logger.error(f"Prediction failed: {exc}")
        return jsonify({"error": "An internal error occurred during prediction."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0" if not debug else "127.0.0.1", port=port, debug=debug)
