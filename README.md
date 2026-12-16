# Shopper Spectrum

## Run
    pip install -r requirements.txt
    streamlit run app.py

Trained models are included. To retrain, run all cells of `Shopper_Spectrum.ipynb`.

## Files
- `Shopper_Spectrum.ipynb`: cleaning, EDA, RFM, clustering, evaluation, recommender
- `backend.py`: model loading, segment prediction, recommendations
- `app.py`: Streamlit frontend
- `models/`: saved models and each customer's segment
- `data/`: dataset
