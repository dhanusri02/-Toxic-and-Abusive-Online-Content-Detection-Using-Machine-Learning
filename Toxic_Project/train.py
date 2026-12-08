import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import joblib

print("Loading data...")
df = pd.read_csv("train.csv")
print("Rows:", len(df))

def clean(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z ]', '', text)
    return text

df['cleaned'] = df['comment_text'].apply(clean)
X = df['cleaned']
y = df['toxic']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# TF-IDF - Internship spec
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), sublinear_tf=True, min_df=3, max_df=0.9, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
rf.fit(X_train_vec, y_train)
pred = rf.predict(X_test_vec)
prob = rf.predict_proba(X_test_vec)[:, 1]
print("RF Accuracy:", accuracy_score(y_test, pred))
print("RF F1:", f1_score(y_test, pred))
print("RF ROC-AUC:", roc_auc_score(y_test, prob))
print(confusion_matrix(y_test, pred))

print("Training XGBoost...")
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100)
    xgb.fit(X_train_vec, y_train)
    pred2 = xgb.predict(X_test_vec)
    prob2 = xgb.predict_proba(X_test_vec)[:, 1]
    print("XGB Accuracy:", accuracy_score(y_test, pred2))
    print("XGB F1:", f1_score(y_test, pred2))
    print("XGB ROC-AUC:", roc_auc_score(y_test, prob2))
    joblib.dump((vectorizer, xgb), "xgb_model.pkl")
    print("XGB saved!")
except Exception as e:
    print("XGB failed:", e)

joblib.dump((vectorizer, rf), "rf_model.pkl")
print("RF saved! Done!")