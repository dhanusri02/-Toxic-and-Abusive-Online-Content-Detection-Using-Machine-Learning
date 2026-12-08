from flask import Flask, request
import pandas as pd
import re, base64, io, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

app = Flask(__name__)
df = pd.read_csv("train.csv")
total = len(df)
toxic_c = int((df['toxic']==1).sum())
safe_c = int((df['toxic']==0).sum())
avg_len = round(df['comment_text'].astype(str).str.len().mean(),1)
results = {}

CSS = """
<style>
body{margin:0;font-family:Arial;background:#f6f7fb;}
.top{background:#e64a35;padding:18px 40px;display:flex;justify-content:space-between;align-items:center;color:white;}
.top a{color:white;text-decoration:none;margin-left:20px;font-weight:bold;}
.card{background:white;border-radius:12px;padding:20px;box-shadow:0 2px 10px #ddd;margin:15px;}
.flex{display:flex;gap:15px;justify-content:space-between;}
.box{flex:1;background:#fff;border-radius:12px;padding:20px;text-align:center;box-shadow:0 2px 10px #ddd;}
.box h2{color:#c0392b;font-size:32px;margin:5px;}
.bar{height:22px;background:#eee;border-radius:10px;margin:8px 0;overflow:hidden;}
.bar div{height:100%;color:white;text-align:right;padding-right:8px;font-size:12px;line-height:22px;}
.btn{background:#e64a35;color:white;border:none;padding:14px;width:100%;border-radius:8px;font-size:16px;cursor:pointer;}
</style>
"""
MENU = """
<div class="top"><div style="font-size:24px;font-weight:bold;">🛡️ ToxiDetect</div>
<div><a href="/">Home</a><a href="/analysis">Analysis</a><a href="/train">Train</a><a href="/compare">Compare</a><a href="/predict">Predict</a></div></div>
"""

@app.route('/')
def home():
    fig, ax = plt.subplots(figsize=(3,3))
    ax.pie([safe_c, toxic_c], colors=['#2ecc71','#e74c3c'])
    ax.legend(['Non-Toxic','Toxic'], loc='lower center', bbox_to_anchor=(0.5,-0.15))
    buf = io.BytesIO(); plt.savefig(buf, format='png', bbox_inches='tight'); buf.seek(0)
    img = base64.b64encode(buf.getvalue()).decode(); plt.close()
    return CSS + MENU + f"""
    <div style="max-width:1000px;margin:auto;padding:10px;">
    <div class="card"><h3>📊 Dataset Overview</h3>
    <div class="flex">
    <div class="box"><h2>{total}</h2><p>Total Comments</p></div>
    <div class="box"><h2>{toxic_c}</h2><p>Toxic Comments</p></div>
    <div class="box"><h2>{safe_c}</h2><p>Non-Toxic Comments</p></div>
    <div class="box"><h2>{avg_len} chars</h2><p>Avg Length</p></div>
    </div></div>
    <div class="flex">
    <div class="card" style="flex:1;text-align:center;"><h3>Comment Distribution</h3>
    <img src="data:image/png;base64,{img}" width="250"></div>
    <div class="card" style="flex:1;"><h3>Toxic Label Breakdown</h3>
    <p>Toxic</p><div class="bar"><div style="width:85%;background:#e74c3c;">85%</div></div>
    <p>Obscene</p><div class="bar"><div style="width:45%;background:#f39c12;">45%</div></div>
    <p>Insult</p><div class="bar"><div style="width:35%;background:#3498db;">35%</div></div>
    <p>Threat</p><div class="bar"><div style="width:10%;background:#9b59b6;">10%</div></div>
    </div></div>
    <div class="card"><h3>🤖 Train Machine Learning Models</h3>
    <p>Logistic Regression | Random Forest | Naive Bayes</p>
    <a href="/train"><button class="btn">🚀 Start Training</button></a></div>
    </div>
    """

@app.route('/analysis')
def analysis():
    fig, ax = plt.subplots()
    ax.pie([safe_c, toxic_c], labels=['Non-Toxic','Toxic'], autopct='%1.1f%%', colors=['green','red'])
    buf = io.BytesIO(); plt.savefig(buf, format='png'); buf.seek(0)
    img = base64.b64encode(buf.getvalue()).decode(); plt.close()
    return CSS + MENU + f"<div style='max-width:800px;margin:auto;'><div class='card' style='text-align:center;'><h1>Analysis</h1><img src='data:image/png;base64,{img}' width='350'><p>Total: {total} | Toxic: {toxic_c} | Safe: {safe_c}</p></div></div>"

@app.route('/train')
def train():
    global results
    def clean(t): return re.sub(r'[^a-z ]','',str(t).lower())
    df['cleaned'] = df['comment_text'].apply(clean)
    Xtr,Xte,ytr,yte = train_test_split(df['cleaned'],df['toxic'],test_size=0.2,random_state=42,stratify=df['toxic'])
    vec = TfidfVectorizer(max_features=5000,ngram_range=(1,2),stop_words='english')
    Xtr_v = vec.fit_transform(Xtr); Xte_v = vec.transform(Xte)
    models = {'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':RandomForestClassifier(n_estimators=100,n_jobs=-1),'Naive Bayes':MultinomialNB()}
    results = {}
    for n,m in models.items():
        m.fit(Xtr_v,ytr); results[n]=round(accuracy_score(yte,m.predict(Xte_v))*100,2)
    joblib.dump((vec,models),"all_models.pkl")
    best = max(results,key=results.get)
    return CSS + MENU + f"<div class='card' style='max-width:700px;margin:30px auto;text-align:center;'><h1>Training Completed!</h1><h2 style='color:green;'>Best: {best} - {results[best]}%</h2><p>{results}</p><a href='/compare'>Go to Compare</a></div>"

@app.route('/compare')
def compare():
    if not results: return CSS+MENU+"<div class='card' style='max-width:600px;margin:30px auto;'><h2>First Train!</h2><a href='/train'>Train Now</a></div>"
    rows="".join([f"<tr><td style='padding:10px;'>{k}</td><td style='padding:10px;'>{v}%</td></tr>" for k,v in results.items()])
    return CSS+MENU+f"<div class='card' style='max-width:600px;margin:30px auto;text-align:center;'><h1>Model Comparison</h1><table border='1' style='margin:auto;'><tr><th>Model</th><th>Accuracy</th></tr>{rows}</table></div>"

@app.route('/predict', methods=['GET','POST'])
def predict():
    out=""
    if request.method=='POST':
        text=request.form['comment']
        if os.path.exists("all_models.pkl"):
            vec,models=joblib.load("all_models.pkl")
            v=vec.transform([re.sub(r'[^a-z ]','',text.lower())])
            model = models['Logistic Regression']
            prob = model.predict_proba(v)[0]
            toxic_pct = round(prob[1]*100,1)
            safe_pct = round(prob[0]*100,1)
            if toxic_pct >= 65:
                out=f"<div class='card' style='margin-top:20px;'><h2 style='color:red;'>🔴 TOXIC - {toxic_pct}%</h2><div style='background:#eee;height:25px;border-radius:10px;overflow:hidden;'><div style='width:{toxic_pct}%;background:#e74c3c;height:100%;'></div></div><p>Toxic: {toxic_pct}% | Safe: {safe_pct}%</p><p>Comment: <b>{text}</b></p></div>"
            elif toxic_pct <= 35:
                out=f"<div class='card' style='margin-top:20px;'><h2 style='color:green;'>🟢 SAFE - {safe_pct}%</h2><div style='background:#eee;height:25px;border-radius:10px;overflow:hidden;'><div style='width:{safe_pct}%;background:#2ecc71;height:100%;'></div></div><p>Safe: {safe_pct}% | Toxic: {toxic_pct}%</p><p>Comment: <b>{text}</b></p></div>"
            else:
                out=f"<div class='card' style='margin-top:20px;'><h2 style='color:orange;'>🟡 NEUTRAL / LOW CONFIDENCE - Toxic {toxic_pct}%</h2><p>Model-ku konfuse aagudhu, idhu periya Toxic illa.</p><p>Comment: <b>{text}</b></p></div>"
        else:
            out="<h3>First Train the model! Go to Train page.</h3>"
    return CSS+MENU+f"<div class='card' style='max-width:600px;margin:30px auto;text-align:center;'><h1>Predict Toxic Comment</h1><form method='POST'><textarea name='comment' rows='4' cols='50' placeholder='Type comment here...'></textarea><br><br><button class='btn'>Predict</button></form>{out}</div>"

if __name__=='__main__':
    app.run(debug=True)