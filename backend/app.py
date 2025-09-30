import re # New import for normalization function
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import io
# NEW IMPORT: Middleware for enabling Cross-Origin Requests
from starlette.middleware.cors import CORSMiddleware 

# --- CRITICAL: TEMPORARILY MOVING normalize_text FUNCTION HERE ---
# The previous SyntaxError was likely due to hidden null byte corruption 
# in the src.preprocessing module file, which prevented Uvicorn from starting.
# We are including the function definition directly in this file to bypass 
# the corrupted import until the file system is cleaned up.

def normalize_text(text: str) -> str:
    """
    Normalizes text by converting to lowercase, removing punctuation, 
    and standardizing whitespace. (Copied from src/preprocessing.py)
    """
    # Convert to lowercase
    text = text.lower()
    
    # Replace any character that is not a letter, number, or whitespace with a single space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    
    # Replace multiple spaces with a single space and remove leading/trailing whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

# The original import is now commented out:
# try:
#     # Assuming the API is run from the project root, this path should work:
#     from src.preprocessing import normalize_text
# except ImportError:
#     # Define a dummy function for immediate feedback if the module is missing
#     print("WARNING: Could not import normalize_text from src.preprocessing. Predictions might fail if text is not clean.")
#     def normalize_text(text): return text

app = FastAPI(
    title="Product Category Predictor API",
    description="API for predicting product categories based on titles using a trained ML model.",
    version="1.0.0"
)

# --- CORS Configuration ---
# Allow all origins, methods, and headers for local development (Streamlit runs on a different port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to specific frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Configuration & Model Loading ---

MODEL_PATH = "models/model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"

# Initialize variables
model = None
vectorizer = None
MODEL_LOADED = False # Use a clear boolean flag instead of a string sentinel

try:
    # Attempt to load the trained model and vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    MODEL_LOADED = True # Set flag to True if successful
    print(f"Successfully loaded model from {MODEL_PATH} and vectorizer from {VECTORIZER_PATH}")

except FileNotFoundError:
    # If files are not found, print an error
    print(f"ERROR: Model or vectorizer file not found. Check paths: {MODEL_PATH}, {VECTORIZER_PATH}")
    # MODEL_LOADED remains False
except Exception as e:
    print(f"ERROR loading model artifacts: {e}")
    # MODEL_LOADED remains False

# --- Request Schemas (Pydantic Models) ---

class Product(BaseModel):
    """Schema for a single product title input."""
    title: str

# --- Health Check and Root Endpoint ---

def _check_model_status():
    """Helper function to check if models are loaded. Raises 503 if not."""
    # Check the boolean flag
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model and vectorizer are not loaded. Check server logs for file path errors. Ensure 'python -m src.train_baseline <data_path>' has been run.")

@app.get("/", status_code=200)
def root():
    """Health check and API info."""
    status = "running" if MODEL_LOADED else "models_failed_to_load"
    return {
        "message": "Product Category Predictor API is running!",
        "status": status,
        "instructions": "Use /predict for single item predictions or /predict_batch for CSV file uploads.",
        "model_loaded": MODEL_LOADED
    }

# --- Prediction Endpoints ---

@app.post("/predict")
def predict(product: Product):
    """Predict the category for a single product title."""
    _check_model_status()
    
    try:
        # Apply normalization before vectorization
        normalized_title = normalize_text(product.title)
        
        # Transform the single title string into a format the model expects
        X = vectorizer.transform([normalized_title])
        prediction = model.predict(X)[0]
        
        return {"category": prediction, "title": product.title}
    
    except Exception as e:
        # Catch prediction-specific errors (e.g., transformation failure)
        raise HTTPException(status_code=500, detail=f"Prediction failed due to internal error: {e}")


@app.post("/predict_batch")
async def predict_batch(
    # Use UploadFile and File(...) for robust file handling
    file: UploadFile = File(..., description="A CSV file containing product titles, typically in a column named 'title'.")
):
    """Predict categories for a batch of products from an uploaded CSV file."""
    _check_model_status()
        
    # Basic file type check based on filename
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV file.")
        
    try:
        # Read file contents asynchronously (crucial for large files and FastAPI performance)
        contents = await file.read()
        
        # Load the CSV data into a Pandas DataFrame from the in-memory bytes
        df = pd.read_csv(io.BytesIO(contents))
        
        # Check if the required 'title' column exists
        if "title" not in df.columns:
            raise HTTPException(status_code=400, detail="CSV file must contain a column named 'title'.")

        # --- Apply normalization to the entire 'title' column ---
        normalized_titles = df["title"].astype(str).apply(normalize_text)

        # Perform batch prediction
        X_batch = vectorizer.transform(normalized_titles) 
        df["predicted_category"] = model.predict(X_batch)
        
        # Return the results as a list of dictionaries (records)
        return df.to_dict(orient="records")
        
    except Exception as e:
        # Catch errors during file processing or prediction
        print(f"Batch prediction error: {e}")
        # Return a clean 500 error for internal processing failures
        raise HTTPException(status_code=500, detail=f"Error processing the batch file: {file.filename}. Detail: {e}")
