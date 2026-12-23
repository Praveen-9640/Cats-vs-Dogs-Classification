import { useRef, useState } from "react";
import "./index.css";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:5000").replace(
  /\/+$/,
  ""
);
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const fileInputRef = useRef(null);

  const handleFileSelect = (file) => {
    if (!file) return;

    setError("");
    setResult(null);

    if (!ALLOWED_TYPES.includes(file.type)) {
      setError("Unsupported file type. Please upload a JPG, PNG, or WEBP image.");
      return;
    }

    if (file.size > MAX_SIZE_BYTES) {
      setError("File is too large. Maximum allowed size is 10 MB.");
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleInputChange = (event) => {
    const file = event.target.files?.[0];
    handleFileSelect(file);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    handleFileSelect(file);
  };

  const handleReset = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return;
    }

    setIsLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          data.error || `Prediction failed (status ${response.status}).`
        );
      }

      setResult({
        prediction: data.prediction,
        confidence: data.confidence,
      });
    } catch (err) {
      if (err.name === "TypeError") {
        setError(
          "Could not connect to the backend server. Make sure the Flask API is running."
        );
      } else {
        setError(err.message || "Something went wrong while predicting.");
      }
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="page">
      <main className="container">
        <header className="header">
          <span className="badge">MobileNetV2 • Transfer Learning</span>
          <h1>Cats vs Dogs Classifier</h1>
          <p className="subtitle">
            Upload a photo of a cat or dog to classify it with confidence.
          </p>
        </header>

        <section className="card">
          {!previewUrl ? (
            <div
              className={`dropzone ${isDragging ? "dropzone-active" : ""}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  fileInputRef.current?.click();
                }
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleInputChange}
                className="hidden-input"
              />
              <div className="dropzone-icon" aria-hidden="true">
                📷
              </div>
              <p className="dropzone-title">
                Drag &amp; drop an image here, or <span>browse</span>
              </p>
              <p className="dropzone-hint">Supports JPG, PNG, WEBP up to 10 MB</p>
            </div>
          ) : (
            <div className="preview-section">
              <div className="preview-frame">
                <img
                  src={previewUrl}
                  alt="Selected preview"
                  className="preview-image"
                />
              </div>
              <p className="file-name">{selectedFile?.name}</p>
            </div>
          )}

          {error && (
            <div className="alert alert-error" role="alert">
              {error}
            </div>
          )}

          {result && (
            <div className="result-card" aria-live="polite">
              <div className="result-header">
                <span className="result-label">Prediction</span>
                <span
                  className={`result-pill ${
                    result.prediction === "Cat" ? "pill-cat" : "pill-dog"
                  }`}
                >
                  {result.prediction === "Cat" ? "🐱 Cat" : "🐶 Dog"}
                </span>
              </div>
              <div className="confidence-row">
                <span>Confidence</span>
                <strong>{result.confidence}%</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
                />
              </div>
            </div>
          )}

          <div className="actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={handlePredict}
              disabled={!selectedFile || isLoading}
            >
              {isLoading ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Predicting...
                </>
              ) : (
                "Predict Image"
              )}
            </button>

            {selectedFile && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleReset}
                disabled={isLoading}
              >
                Clear
              </button>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
