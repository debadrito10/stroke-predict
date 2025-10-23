@'
# Stroke Prediction (Educational Demo)

> Not for clinical use. Built with scikit-learn + XGBoost.  
> Trains a model, saves artifacts, runs a tiny Streamlit UI.

## Quickstart (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt

# Put your CSV at data\stroke-data.csv with a column named "stroke" (0/1)
python .\train.py --csv .\data\stroke-data.csv
python .\predict.py --input_csv .\data\stroke-data.csv --output_csv .\predictions.csv

streamlit run .\app.py
