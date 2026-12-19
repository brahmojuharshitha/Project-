# Agriculture Crop Prediction Using Machine Learning

## Project overview
This project predicts a suitable crop label from seven inputs: Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, soil pH and rainfall. It uses a Random Forest classification model and a Streamlit interface.

## Important dataset note
The included `data/crop_recommendation_demo.csv` is a **synthetic demonstration dataset** created to make the project runnable immediately. It is not verified farm/field data and must not be presented as real survey data. For a stronger academic submission, replace it with a verified crop recommendation dataset and mention its source. A commonly used public dataset has the same seven features and a crop label: https://github.com/niteshwayakar/Crop-Recommendation/blob/main/Crop_recommendation.csv

## Run on Google Colab
1. Upload this ZIP to Google Drive and extract it, or upload the Python and CSV files separately.
2. In a Colab cell run: `!pip install -r requirements.txt`
3. Upload `data/crop_recommendation_demo.csv` and `train_model.py` into the Colab working folder (or open the extracted project folder).
4. Run: `!python train_model.py`
5. To launch the web app locally, use the steps below.

## Run on a laptop
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Run `pip install -r requirements.txt`
4. Run `python train_model.py`
5. Run `streamlit run app.py`
6. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Files
- `app.py` – Streamlit user interface.
- `train_model.py` – trains and evaluates the Random Forest model.
- `data/crop_recommendation_demo.csv` – demonstration dataset.
- `requirements.txt` – required Python libraries.
- `Project_Report.pdf` – project report.

## Limitations
Predictions depend on the dataset. Soil type, season, irrigation, location, pests, seed variety and market conditions are not model inputs. Treat results as educational suggestions, not agricultural advice.
