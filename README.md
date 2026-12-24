# Machine Learning Projects

Four small end-to-end machine learning projects in Python, from data cleaning to model comparison.

| Project | Notebook | Task | Result on test data |
|---|---|---|---|
| SMS spam detection | [sms-spam-detection.ipynb](sms-spam-detection.ipynb) | Text classification | 97.2% accuracy, 100% precision (Multinomial Naive Bayes) |
| Used car prices | [car-price-prediction.ipynb](car-price-prediction.ipynb) | Regression | R² 0.92 (default XGBoost), 0.91 (KNN) |
| Salary vs experience | [salary-vs-experience.ipynb](salary-vs-experience.ipynb) | Simple linear regression | R² 0.97 (30 rows in total) |
| ER visit risk | [er-visit-risk.ipynb](er-visit-risk.ipynb) | Regression and Streamlit app | Demo only, see below |

## SMS spam detection

- **Data:** UCI SMS Spam Collection, 5,572 messages (5,169 after removing duplicates)
- **Steps:** tokenization, stop-word removal, stemming, TF-IDF with 3,000 features, then 11 classifiers compared
- **Why Naive Bayes:** it flagged no normal message as spam in the test set. It missed 29 of 138 spam messages.

## Used car prices

- **Data:** 15,411 used cars listed on CarDekho, in [data/cardekho_1.csv](data/cardekho_1.csv)
- **Steps:** cleaning, encoding, scaling, then XGBoost, KNN and SVR compared
- The notebook reads `cardekho_1csv.csv`, so change that path to `data/cardekho_1.csv` before running it.

## ER visit risk

A learning demo that shows how to take a model from notebook to web app. The data is **15 rows typed into the notebook**, so the scores mean little and the app must not be used for medical decisions.

```bash
cd er-visit-app
pip install -r requirements.txt
streamlit run app.py
```

## Run the notebooks

```bash
pip install jupyter pandas numpy scikit-learn xgboost nltk matplotlib seaborn plotly
jupyter notebook
```

The SMS and salary datasets are not included in this repository.

## Known limitations

- In the SMS project, TF-IDF is fitted before the train/test split. Fitting it on the training set only would give a stricter score.
- In the car price project, the tuned XGBoost scored lower on the test set (R² 0.80) than the default one.

## Author

Sujan Aryal · [GitHub](https://github.com/sujan7787)
