# 🌾 Forecasting Crop Yields with Machine Learning

An end-to-end data mining and machine learning project with these parts:
- **Data:** builds its own dataset from **FAOSTAT and the World Bank**, covering **181 countries, 10 crops, 1990–2023**.
- **Forecasting:** predicts next season's crop yield and gives a **5-year forecast with uncertainty ranges**.
- **Classification:** labels each season **Low / Medium / High**.
- **Pattern mining:** finds association rules linking farming conditions to yield.
- **Clustering:** groups countries by agro-climatic profile.

Forecasts are checked against FAO's **real 2024 yields**.

![Bangladesh 5-year forecast](figures/19_bangladesh_5yr.png)

## Highlights

| Task | Chosen model | Test result (2019–2023, unseen years) |
|---|---|---|
| Yield forecasting (regression) | Multiple Linear Regression | **R² 0.962**, RMSE 8.5% lower than the naive "same as last season" baseline |
| Season tier (classification) | Random Forest (tuned) | Macro F1 0.912, **ROC-AUC 0.980** |
| 5-year forecasting | Direct models + blend with persistence | Error grows from ~4% (1 year) to ~8% (5 years); 80% ranges held the real value 80–83% of the time |
| Country grouping (clustering) | K-Means, k = 2 | Silhouette 0.327 |
| Pattern discovery (association rules) | FP-Growth / Apriori | {High pesticide, Cool, Moderate rain} → High yield: confidence 78%, lift 2.33 |

**What makes this project different**
- **Real, recent data from the original sources.** `data/fetch_raw.py` downloads FAOSTAT yields and pesticide use and World Bank yearly temperature and rainfall. `data/build_dataset.py` joins them on ISO country codes.
- **Automatic monthly refresh.** A GitHub Action re-downloads the data, retrains the models when anything changed, and commits the results. Streamlit Cloud then redeploys the app.
- **Time-based evaluation.** Models train on 1990–2018 and are tested on 2019–2023, with cross-validation in expanding time windows. Model choice uses the **one-standard-error rule** on cross-validation scores, never the test set.
- **Honest baselines.** Every model is compared with "this season = last season". The best regression model cuts the largest errors, but on FAO's 2024 figures the naive rule had a smaller *typical* error. The notebook reports that rather than hiding it.
- **Multi-year forecasting done properly.** Direct vs recursive strategies, a validation origin for choosing the method, a test origin for scoring it, and uncertainty ranges calibrated on past errors.

## Algorithms covered

| Category | Algorithms |
|---|---|
| Regression | Simple Linear Regression, Multiple Linear Regression, Decision Tree, Random Forest, k-NN |
| Classification | Logistic Regression, Decision Tree, Random Forest, k-NN, Naive Bayes |
| Clustering | K-Means (elbow + silhouette), Hierarchical (Ward, dendrogram), DBSCAN (k-distance plot) |
| Association rule mining | Apriori, FP-Growth; support, confidence, lift |
| Dimensionality reduction | PCA |
| Evaluation & tuning | Train/test split, time-series cross-validation, over/underfitting curve, Grid Search, Random Search, one-standard-error rule |
| Forecasting | Persistence baseline, recursive vs direct multi-horizon models, forecast blending, empirical prediction intervals |
| Preprocessing | Data collection and integration, missing values, duplicates, IQR and Z-score outliers, log transforms, one-hot encoding, standardisation, correlation-based feature selection, lag and trend features |

## Project structure

```
crop-yield-ml/
├── crop_yield_ml_project.ipynb        # main notebook (executed, with all outputs)
├── crop_yield_ml_project.html         # same notebook as a web page, no Python needed
├── data/
│   ├── fetch_raw.py                   # downloads FAOSTAT + World Bank source files
│   ├── build_dataset.py               # joins them into one table
│   ├── yield_fao_wb.csv               # the dataset (1990-2023)
│   ├── yield_fao_wb_latest_yields.csv # newer yields (2024), used to check forecasts
│   ├── data_info.json                 # when and from what the data was built
│   └── yield_df.csv                   # older Kaggle version (to 2013), kept for comparison
├── figures/                           # all charts as PNG, plus 5 interactive Plotly charts as .html
├── models/crop_yield_models.joblib    # one-season regressor + classifier, 5 horizon models
├── app/streamlit_app.py               # Streamlit web app (live demo)
├── app/requirements.txt               # pinned versions for the app
├── .github/workflows/refresh-data.yml # monthly data refresh + retraining
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook crop_yield_ml_project.ipynb
```
Run all cells. The full notebook takes about 15–20 minutes, mostly for hyperparameter tuning.

To rebuild the data from the sources yourself:
```bash
python data/fetch_raw.py rawdata
python data/build_dataset.py rawdata data/yield_fao_wb.csv
```

**Interactive charts:** five key charts also have Plotly versions you can hover and zoom: yield trend, country clusters, model comparison, predicted vs actual, and the Bangladesh 5-year forecast. They show when the notebook is run, in `crop_yield_ml_project.html`, and as standalone pages in `figures/*_interactive.html`. GitHub's notebook preview can't display Plotly, so the Matplotlib/Seaborn versions sit right above each one.

## Live demo app (Streamlit)

`app/streamlit_app.py` has two tabs:
- **Next season:** the forecast, its Low/Medium/High tier and FAO's published figure where one exists, with what-if sliders for temperature, rainfall and pesticides.
- **5-year outlook:** a forecast with an 80% range.

Run it locally:
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Deploy it free on [Streamlit Community Cloud](https://share.streamlit.io): **Create app** → choose this repository → branch `main` → main file path `app/streamlit_app.py` → **Advanced settings** → Python **3.13** → **Deploy**. `app/requirements.txt` pins the library versions the model was trained with, so the saved model loads correctly.

## Automatic data refresh (GitHub Actions)

`.github/workflows/refresh-data.yml` runs on the 1st of every month, and you can also start it by hand from the **Actions** tab with **Run workflow**. It works like this:
1. Downloads the latest FAOSTAT and World Bank files and rebuilds `data/yield_fao_wb.csv`.
2. If nothing changed, it stops there. FAO publishes new yields about once a year, so most runs end at this step.
3. If the data changed, it re-runs the notebook, which retrains and saves the models, and commits the new data, models and figures.
4. Streamlit Community Cloud notices the new commit and redeploys the app.

For the workflow to push, go to **Settings → Actions → General → Workflow permissions** in the repository and choose **Read and write permissions**.

## Key findings

1. **Yields are very persistent.** Last season's yield and the 3-season average carry almost all of the model's weight, and "same as last season" is a hard baseline to beat.
2. **Tree models can't extrapolate.** The test years contain record yields that the Random Forest could not reach, while the linear model followed the trend.
3. **Multi-year forecasts:** feeding forecasts back in (recursive) compounds errors. Direct models blended with persistence did best from 3 years ahead.
4. **Input intensity goes with high yields.** High pesticide use in cool, moderately rainy climates is followed by a High-yield season 78% of the time (2.3× chance). This is co-occurrence, not proof of cause.
5. **Two broad farming systems:** warm, wetter, lower-input countries (yields ≈26% below the global median) and temperate, high-input countries (≈50% above). Bangladesh groups with Indonesia, Vietnam and Thailand.

![Clusters](figures/13_clusters.png)

## Limitations & next steps
- The data is national and yearly. It has no districts, monsoon timing, irrigation or fertiliser. What-if results show how the model responds to inputs; they are not causal effects.
- Next steps: add fertiliser use and season-level weather, use district-level Bangladesh data (BBS), and try gradient boosting.

## Data sources
- FAO. *FAOSTAT: Crops and livestock products* (release of 31 Dec 2025) and *Pesticides Use*. [fao.org/faostat](https://www.fao.org/faostat/), licensed CC BY 4.0.
- World Bank. *Climate Change Knowledge Portal*, observed climate data (CRU TS 4.08). [climateknowledgeportal.worldbank.org](https://climateknowledgeportal.worldbank.org/)
- The older Kaggle *Crop Yield Prediction Dataset* (to 2013), built from the same sources, is kept in `data/yield_df.csv` for comparison.
