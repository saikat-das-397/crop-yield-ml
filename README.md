# 🌾 Forecasting Crop Yields with Machine Learning

An end-to-end data mining and machine learning project that forecasts next season's crop yield, classifies seasons as **Low / Medium / High**, mines association rules linking farming conditions to yield, and clusters countries by agro-climatic profile. It uses 24 years of FAO and World Bank data covering **101 countries and 10 crops**, and ends with forecasts for **Bangladesh in 2014**.

![Model comparison](figures/14_model_comparison.png)

## Highlights

| Task | Best model | Test result (2009–2013, unseen years) |
|---|---|---|
| Yield forecasting (regression) | Random Forest (tuned) | **R² 0.969**, MAPE 12.2%, RMSE 5.7% lower than the naive baseline |
| Season tier (classification) | Random Forest (tuned) | Macro F1 0.874, **ROC-AUC 0.968** |
| Country grouping (clustering) | K-Means, k = 3 | Silhouette 0.363 |
| Pattern discovery (association rules) | FP-Growth / Apriori | Top rule: {High pesticide, Cool, Moderate rain} → High yield, confidence 82%, lift 2.45 |

**What makes this project different**
- **Leakage found and fixed.** The raw data repeats each country-crop-year once per weather station. Merging those rows (28,242 → 13,130) stopped the same answer appearing in both the training and test data.
- **Time-based evaluation.** Models are trained on 1990–2008 and tested on 2009–2013, with cross-validation in expanding time windows. No information from the future leaks into training.
- **An honest baseline.** Every model is compared with "this season = last season". Beating that baseline is the real test, and the best model does, by a modest margin.
- **A data-quality discovery.** Rainfall turns out to be a fixed per-country average, not that year's rainfall. That changes how the model's what-if results should be read.

## Algorithms covered

| Category | Algorithms |
|---|---|
| Regression | Simple Linear Regression, Multiple Linear Regression, Decision Tree, Random Forest, k-NN |
| Classification | Logistic Regression, Decision Tree, Random Forest, k-NN, Naive Bayes |
| Clustering | K-Means (elbow + silhouette), Hierarchical (Ward, dendrogram), DBSCAN (k-distance plot) |
| Association rule mining | Apriori, FP-Growth; support, confidence, lift |
| Dimensionality reduction | PCA |
| Evaluation & tuning | Train/test split, time-series cross-validation, over/underfitting curve, Grid Search, Random Search |
| Preprocessing | Missing values, duplicates, data integration, IQR and Z-score outliers, log transforms, one-hot encoding, standardisation, correlation-based feature selection, lag features |

## Project structure

```
crop-yield-ml/
├── crop_yield_ml_project.ipynb   # main notebook (executed, with all outputs)
├── crop_yield_ml_project.html    # same notebook as a web page, no Python needed
├── data/yield_df.csv             # dataset
├── figures/                      # all charts as PNG, plus 4 interactive Plotly charts as .html
├── models/crop_yield_models.joblib  # trained regressor and classifier
├── app/streamlit_app.py          # Streamlit web app (live demo)
├── app/requirements.txt          # pinned versions for the app
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook crop_yield_ml_project.ipynb
```
Run all cells. The full notebook takes about 3–4 minutes, mostly for hyperparameter tuning.

**Interactive charts:** four key charts (yield trend, country clusters, model comparison, predicted vs actual) also have Plotly versions you can hover and zoom. They show when the notebook is run, in `crop_yield_ml_project.html`, and as standalone pages in `figures/*_interactive.html`. GitHub's notebook preview can't display Plotly, so the Matplotlib/Seaborn versions sit right above each one.

## Live demo app (Streamlit)

`app/streamlit_app.py` is a small web app built on the saved model: pick a country and crop, move the temperature and pesticide sliders, and see next season's forecast, its Low/Medium/High tier and the yield history.

Run it locally:
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Deploy it free on [Streamlit Community Cloud](https://share.streamlit.io): **Create app** → choose this repository → branch `main` → main file path `app/streamlit_app.py` → **Advanced settings** → Python **3.13** → **Deploy**. `app/requirements.txt` pins the library versions the model was trained with, so the saved model loads correctly.

## Key findings

1. **Yields are very persistent.** Last season's yield explains most of this season's yield, and history features account for over 90% of the Random Forest's feature importance.
2. **Tuning fixes overfitting.** An unconstrained Decision Tree memorises the training data (training error 0, validation error 0.31). Limiting its depth cut test RMSE by 21%.
3. **Naive Bayes struggles** because its independence assumption is broken by highly correlated features.
4. **Input intensity goes with high yields.** Association rules show that high pesticide use in cool, moderately rainy climates is followed by a High-yield season 82% of the time (2.5× chance). This is co-occurrence, not proof of cause.
5. **Countries fall into three farming systems:** temperate high-input (yields ≈57% above the global median), warm low-input (≈39% below) and humid tropics. Bangladesh sits in the humid-tropics group with India, Thailand and Indonesia.

![Clusters](figures/13_clusters.png)

## Limitations & next steps
- The data is national-level only, with no real year-to-year rainfall, irrigation or fertiliser figures. What-if results show how the model responds to inputs; they are not causal effects.
- Next steps: add annual weather data (CHIRPS/ERA5), use district-level Bangladesh data (BBS), try gradient boosting, and serve the model through a Streamlit app.

## Data source
*Crop Yield Prediction Dataset*, compiled from [FAO](https://www.fao.org/faostat/) and [World Bank](https://data.worldbank.org/) open data and published on Kaggle.
