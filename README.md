# Cats vs Dogs Image Classification

A lightweight, beginner-friendly image classification web application using **Python + Flask** for the backend, **React + Vite** for the frontend, and **MobileNetV2** (transfer learning with ImageNet pretrained weights), with **ONNX Runtime CPU** optimization and automatic Keras fallback.

---

## Architecture

```text
┌────────────────────────┐       POST /predict (multipart/form-data)       ┌──────────────────────────────┐
│   React + Vite UI      │ ──────────────────────────────────────────────► │   Flask API (backend/app.py) │
│   (Dark Theme, Drag &  │ ◄────────────────────────────────────────────── │   • ONNX Runtime CPU primary │
│    Drop, Preview)      │       JSON: { prediction, confidence, engine }  │   • Keras (.keras) fallback  │
└────────────────────────┘                                                 └──────────────────────────────┘
```

### Project Structure

```text
Cat-and-dogs/
├── backend/
│   ├── model/
│   │   ├── cats_vs_dogs_mobilenetv2.keras   # Trained Keras model (placed after training)
│   │   └── cats_vs_dogs_mobilenetv2.onnx    # Optional ONNX model (generated via convert_to_onnx.py)
│   ├── app.py                               # Flask API server (/, /health, /predict)
│   ├── train.py                             # Standalone MobileNetV2 training & evaluation script
│   ├── convert_to_onnx.py                   # Converts .keras model to .onnx and verifies parity
│   ├── benchmark.py                         # Benchmarks Keras vs ONNX Runtime CPU latency & size
│   └── requirements.txt                     # Python dependencies (Windows 11 & Linux/Render)
├── frontend/
│   ├── src/
│   │   ├── App.jsx                          # Main React UI
│   │   ├── index.css                        # Responsive dark-theme styles
│   │   └── main.jsx                         # React entry point
│   ├── .env                                 # Local VITE_API_URL
│   ├── .env.example                         # Example local env
│   ├── .env.production.example              # Example production env for Vercel
│   ├── vercel.json                          # Vercel build configuration
│   ├── package.json
│   └── vite.config.js
├── notebooks/
│   └── train_cats_vs_dogs_colab.ipynb       # Ready-to-run Google Colab training notebook
├── render.yaml                              # Render deployment blueprint (no Docker)
├── .gitignore
└── README.md
```

---

## Prerequisites (Windows 11)

- **Python 3.10 – 3.12** (with `pip`)
- **Node.js 18+** (with `npm`)

---

## 1. Local Setup

### Backend (Flask)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

> **PowerShell Note:** If script activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or use Command Prompt (`venv\Scripts\activate.bat`).

### Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

- Frontend runs at `http://localhost:5173`
- Backend runs at `http://127.0.0.1:5000`
- Configure `VITE_API_URL` in `frontend/.env` (default: `http://127.0.0.1:5000`).

---

## 2. Model Training (MobileNetV2 Transfer Learning)

Training is completely separate from the Flask server. The dataset should contain `Cat/` and `Dog/` subdirectories (e.g., Kaggle / Microsoft Cats vs Dogs `PetImages/`).

### Option A: Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/train_cats_vs_dogs_colab.ipynb` (or create a new notebook with **T4 GPU** enabled under `Runtime -> Change runtime type`).
2. Run the cells in order:
   - Download & extract the dataset:
     ```python
     !wget -q --show-progress https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip
     !unzip -q kagglecatsanddogs_5340.zip -d data
     ```
   - Upload `backend/train.py` and run training:
     ```python
     !python train.py --data-dir data/PetImages --epochs 10 --batch-size 32 --output cats_vs_dogs_mobilenetv2.keras
     ```
   - Download the trained model:
     ```python
     from google.colab import files
     files.download("cats_vs_dogs_mobilenetv2.keras")
     ```
3. Place the downloaded file at:
   ```text
   backend/model/cats_vs_dogs_mobilenetv2.keras
   ```
4. Restart the Flask backend (`python app.py`) to load the trained model.

### Option B: Local Training

```powershell
cd backend
.\venv\Scripts\Activate.ps1
python train.py --data-dir C:\path\to\PetImages --epochs 10 --batch-size 32
```

The script automatically skips corrupted images, splits data **70% train / 15% validation / 15% test**, applies data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`), evaluates **Accuracy, Precision, Recall, and F1-score** on the test set, and saves `backend/model/cats_vs_dogs_mobilenetv2.keras`.

---

## 3. ONNX Optimization & Benchmarking

Once `backend/model/cats_vs_dogs_mobilenetv2.keras` is in place:

1. **Convert to ONNX**:
   ```powershell
   cd backend
   .\venv\Scripts\Activate.ps1
   python convert_to_onnx.py
   ```
   This generates `backend/model/cats_vs_dogs_mobilenetv2.onnx` and verifies output parity against Keras.

2. **Benchmark Keras vs ONNX Runtime CPU**:
   ```powershell
   python benchmark.py --image-dir C:\path\to\sample_images --runs 50
   ```
   This measures actual average inference latency (ms), model file sizes (MB), and prediction agreement, and writes the results to `backend/benchmark_report.md`.

3. **Automatic ONNX + Keras Fallback**:
   When `backend/model/cats_vs_dogs_mobilenetv2.onnx` exists, `app.py` serves predictions via **ONNX Runtime CPU** and automatically falls back to `cats_vs_dogs_mobilenetv2.keras` if the ONNX model is absent or fails.

---

## 4. API Documentation

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | API metadata, `model_loaded`, and active `inference_backend` (`"onnx"` or `"keras"`). |
| `/health` | `GET` | Health check returning `{"status": "ok", "model_loaded": true/false, "inference_backend": ...}`. |
| `/predict` | `POST` | Accepts `multipart/form-data` with field `image` (`.jpg`, `.jpeg`, `.png`, `.webp`, max 10 MB). Returns `{"prediction": "Cat" \| "Dog", "confidence": 98.45, "engine": "onnx" \| "keras"}`. |

Error responses return JSON `{"error": "..."}` with appropriate HTTP status codes (`400` invalid/missing/empty file, `413` file > 10 MB, `503` model not loaded, `500` internal error).

---

## 5. Production Deployment (No Docker)

Both trained model files (`backend/model/cats_vs_dogs_mobilenetv2.keras` at 9.21 MB and `backend/model/cats_vs_dogs_mobilenetv2.onnx` at 8.51 MB) are explicitly tracked via `.gitignore` exceptions so they are included in your deployment package, while virtualenvs, datasets, and temporary files remain ignored.

### Backend on Render

1. Push your repository to GitHub.
2. Create a new **Web Service** on [Render](https://render.com/) (or deploy via `render.yaml`):
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3` (`PYTHON_VERSION=3.12.10`, also pinned in `backend/runtime.txt`)
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
   - **Health Check Path**: `/health`
   - **Environment Variables**:
     - `PYTHON_VERSION=3.12.10`
     - `FLASK_DEBUG=false`
     - `CORS_ORIGINS=https://your-vercel-app.vercel.app` (comma-separated if multiple)

### Frontend on Vercel

1. Import the repository in [Vercel](https://vercel.com/) with **Root Directory** set to `frontend` (uses `frontend/vercel.json`).
2. **Framework Preset**: `Vite`
3. **Build Command**: `npm run build`
4. **Output Directory**: `dist`
5. Set the environment variable in Vercel:
   - `VITE_API_URL=https://your-render-backend.onrender.com`
6. Deploy — Vercel builds `dist/` and connects to your Render API.
