import streamlit as st
import requests
import pandas as pd
import io

API_URL = "http://127.0.0.1:8000"  # Use 127.0.0.1 instead of localhost

st.set_page_config(page_title="Product Category Predictor", layout="centered")
st.title("🛒 NLP Product Title Category Predictor")
st.markdown("Connects to a FastAPI backend for category predictions.")

st.sidebar.header("Options")
mode = st.sidebar.radio("Mode", ["Single prediction", "Batch CSV Prediction"])

# --- Single Prediction Mode ---

if mode == "Single prediction":
    st.header("Single Product Title")
    title = st.text_input("Enter product title", "Samsung Galaxy S23 Ultra, 256GB, Green")

    if st.button("Predict Category", type="primary"):
        if not title:
            st.warning("Please enter a product title.")
        else:
            with st.spinner('Contacting API and predicting...'):
                try:
                    # Send JSON payload to /predict endpoint
                    resp = requests.post(f"{API_URL}/predict", json={"title": title}, timeout=15)
                    
                    if resp.status_code == 200:
                        category = resp.json().get('category', 'N/A')
                        st.success(f"Predicted Category: **{category}**")
                    else:
                        # Handle API errors, including 503 if models didn't load
                        error_detail = resp.json().get('detail', 'Unknown error.')
                        st.error(f"❌ API Error ({resp.status_code}): {error_detail}")
                        if resp.status_code == 503:
                             st.info("Tip: Ensure the model files (model.pkl, vectorizer.pkl) are in the correct 'models/' directory in the backend.")
                             
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ Connection Error: Cannot connect to backend. Make sure FastAPI is running with:\n\n`uvicorn backend.app:app --reload`")
                except Exception as e:
                    st.error(f"Unexpected error: {str(e)}")

# --- Batch Prediction Mode ---

elif mode == "Batch CSV Prediction":
    st.header("Batch Prediction via CSV Upload")
    st.info("Upload a CSV file that contains a column named **`title`** for prediction.")
    
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        
        try:
            # 1. Load the file into a DataFrame to validate the 'title' column
            # Note: uploaded_file behaves like a standard file handle.
            df_preview = pd.read_csv(uploaded_file)
            
            # 2. Reset file pointer for the API upload later
            uploaded_file.seek(0) 

            if "title" not in df_preview.columns:
                st.error("CSV file must contain a column named **`title`**.")
                st.dataframe(df_preview.head())
            else:
                st.success(f"File uploaded successfully. Found {len(df_preview)} records.")
                st.dataframe(df_preview.head()) # Show preview
                
                if st.button("Run Batch Prediction", type="primary"):
                    with st.spinner('Sending CSV to API and waiting for predictions (may take a moment)...'):
                        
                        # --- CORRECT API CALL for file upload ---
                        # The API expects the file bytes, sent via the 'files' parameter, not 'json'.
                        uploaded_file.seek(0) # Ensure pointer is at the start before sending
                        
                        # Use requests 'files' parameter to upload the file object
                        files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'text/csv')}
                        
                        try:
                            # Increased timeout for potentially long batch operations
                            resp = requests.post(f"{API_URL}/predict_batch", files=files, timeout=60) 

                            if resp.status_code == 200:
                                # API returns a list of dictionaries (records)
                                results = resp.json()
                                df_results = pd.DataFrame(results)
                                
                                st.success("✅ Batch prediction complete!")
                                
                                # Display results
                                st.subheader("Prediction Results")
                                st.dataframe(df_results)
                                
                                # Download button
                                csv_output = df_results.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="Download Predicted CSV",
                                    data=csv_output,
                                    file_name="predicted_categories.csv",
                                    mime="text/csv"
                                )
                                
                            else:
                                # Handle API errors (including 400 validation from API)
                                error_detail = resp.json().get('detail', f"Status code {resp.status_code}")
                                st.error(f"❌ Batch API Error: {error_detail}")
                                
                        except requests.exceptions.ConnectionError:
                            st.error("⚠️ Connection Error: Cannot connect to backend. Run FastAPI first:\n\n`uvicorn backend.app:app --reload`")
                        except Exception as e:
                            st.error(f"Unexpected error during API communication: {str(e)}")

        except pd.errors.ParserError:
            st.error("Error parsing the CSV file. Please ensure it is correctly formatted.")
        except Exception as e:
            st.error(f"An unexpected error occurred during file handling: {e}")
