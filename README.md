# Data Preprocessing Toolkit

A desktop app (Python, Tkinter) for preparing a tabular dataset for machine learning. Load a CSV or Excel file, apply a technique, see the result as a table and a before/after chart, and save the processed file.

Academic project, B.Tech CSE (AI & ML), UPES Dehradun.

## Features: 18 techniques in 4 stages

| Stage | Techniques |
|---|---|
| **Data cleaning** | Remove duplicates, handle missing values (median / fill), fix inconsistencies, outlier detection, outlier capping (IQR) |
| **Data integration** | Schema matching, entity resolution, correlation analysis, conflict resolution |
| **Data transformation** | Min-Max normalisation, Z-score standardisation, log transform, label encoding, aggregation |
| **Data reduction** | Variance threshold, PCA (components for 95% variance), random sampling, stratified sampling |

Each technique shows the data table and a chart, and the processed result can be saved as CSV or Excel.

Built with pandas, NumPy, scikit-learn (scalers, PCA, VarianceThreshold, LabelEncoder), Matplotlib and Tkinter.

## Project structure

```
data-preprocessing-toolkit/
├── app/data_preprocessing_app.py   # the application
├── assets/                         # window background and button images
├── data/                           # sample dataset
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python app/data_preprocessing_app.py
```

1. Click a stage (for example Data Cleaning).
2. Choose a file with the file button (the sample is in `data/`).
3. Click a technique in the sidebar and read the output.
4. Save the processed data.

## Sample data

`data/rs_status_bill_passed_assent-1952-2016.csv`: status of bills passed by the Rajya Sabha, 1952 to 2016 (727 rows, 10 columns).

## Limitations

- The sample dataset is already clean (no duplicates, no missing values, and every bill has the same status), so cleaning and sampling steps show little change on it. Test the app with a messier file to see their effect.
- The whole app is one large file and there are no automated tests.
- Techniques are applied to one file at a time; there is no pipeline that chains steps and exports reusable code.

## Possible improvements

- Split the code into modules (cleaning, integration, transformation, reduction, interface).
- Add tests for each technique with small example DataFrames.
- Add a pipeline mode that records the chosen steps and saves them as a scikit-learn `Pipeline`.

## Author

Garvit Jain, B.Tech CSE (AI & ML), UPES Dehradun
