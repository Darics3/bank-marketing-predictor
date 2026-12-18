# Bank Marketing Predictor

**Team Monterey** — Introduction to Machine Learning, Final Project

🔗 **Live app:** https://monterey-bank-marketing.streamlit.app/

A Streamlit web app that predicts whether a bank client will **subscribe to a term deposit** after a direct marketing (phone) campaign. The user enters client and campaign details, clicks **Predict**, and gets a **YES / NO** answer from a saved Linear SVM model.

## Dataset

[Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (UCI, Portuguese bank, `bank-full.csv`)

- 45,211 clients, 16 input features + target `y` (subscribed: yes/no)
- Imbalanced classes: **88.3% no / 11.7% yes**
- `duration` was **removed** because the call duration is only known after the call (data leakage)
- Engineered feature: `previously_contacted = (pdays != -1)`

## Preprocessing

- One-hot encoding of 9 categorical features (`drop_first=True`) → 42 features
- Stratified 80/20 train/test split (`random_state=42`)
- `StandardScaler` on 6 numeric features (`age`, `balance`, `day`, `campaign`, `pdays`, `previous`), fitted on training data only

## Models compared (test set)

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | 5-fold CV F1 (yes) |
|---|---|---|---|---|---|
| Logistic Regression | 0.893 | 0.664 | 0.178 | 0.280 | 0.274 ± 0.012 |
| Decision Tree (max_depth=7) | 0.894 | 0.644 | 0.207 | 0.313 | 0.293 ± 0.013 |
| **Linear SVM (balanced)** ✅ | 0.758 | 0.268 | **0.619** | **0.374** | **0.373 ± 0.005** |

**Why Linear SVM?** Because the data is imbalanced, accuracy is misleading — a model that always says "no" would get 88%. We chose the model with the best **F1 and recall for the "yes" class**: it finds ~62% of real subscribers, compared to ~18–21% for the other models.

**Limitation:** with `class_weight="balanced"` the model produces many false positives (precision ≈ 27%), so it predicts "YES" more often than clients actually subscribe.

## Repository structure

| File | Description |
|---|---|
| `app.py` | Streamlit app (loads the saved model, no retraining) |
| `model.joblib` | Saved Linear SVM + scaler + feature columns + categories |
| `requirements.txt` | Library versions used for training and deployment |
| `bank-full.csv` | Dataset |
| `Team_1_Week2_EDA_Preprocessing.ipynb` | EDA and preprocessing |
| `Team_1_Week3_Modelling.ipynb` | Model training, evaluation and export |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
