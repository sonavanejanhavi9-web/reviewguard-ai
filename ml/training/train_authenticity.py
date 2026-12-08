"""Train a genuine/fake TF-IDF + linguistic-feature classifier.
Default columns: review_text, label (labels genuine/fake). Optional rating and verified_purchase.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'ml'/'models'; DATA=ROOT/'ml'/'datasets'/'authenticity'
PROMO=['buy now','must buy','best product ever','100% guaranteed','life changing','five stars','highly recommend to everyone','limited offer']
def features(texts, ratings=None, verified=None):
 rows=[]
 for i,text in enumerate(texts):
  s=str(text); words=re.findall(r'\b\w+\b',s); low=s.lower(); rating=float(ratings.iloc[i]) if ratings is not None and pd.notna(ratings.iloc[i]) else 3
  v=verified.iloc[i] if verified is not None else None
  rows.append([len(s),len(words),len(set(w.lower() for w in words))/(len(words) or 1),s.count('!'),sum(c.isupper() for c in s)/(len(s) or 1),sum(low.count(p) for p in PROMO),int(str(v).lower() in ('true','1','yes','y','verified')),int(rating>=4 and any(w in low for w in ['bad','poor','terrible','disappointing']))])
 return csr_matrix(np.asarray(rows,dtype=float))
def main():
 p=argparse.ArgumentParser(); p.add_argument('--csv'); p.add_argument('--text-column',default='review_text'); p.add_argument('--label-column',default='label'); p.add_argument('--rating-column',default='rating'); p.add_argument('--verified-column',default='verified_purchase'); args=p.parse_args()
 files=[Path(args.csv)] if args.csv else sorted(DATA.glob('*.csv'))
 if not files: sys.exit(f'No authenticity CSV found in {DATA}. Add a separately labelled genuine/fake dataset or pass --csv.')
 df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True); df.columns=[str(c).strip() for c in df.columns]
 if args.text_column not in df or args.label_column not in df: sys.exit(f'Required columns: {args.text_column}, {args.label_column}. Found: {list(df.columns)}')
 df=df.dropna(subset=[args.text_column,args.label_column]).copy(); df[args.label_column]=df[args.label_column].astype(str).str.strip().str.lower()
 mapping={'genuine':'genuine','real':'genuine','authentic':'genuine','0':'genuine','false':'genuine','fake':'fake','spam':'fake','suspicious':'fake','1':'fake','true':'fake'}
 df[args.label_column]=df[args.label_column].map(mapping); df=df.dropna(subset=[args.label_column])
 if len(df)<12 or df[args.label_column].nunique()<2: sys.exit('Need at least 12 rows with both genuine and fake labels.')
 texts=df[args.text_column].astype(str).reset_index(drop=True); labels=df[args.label_column].reset_index(drop=True)
 ratings=df[args.rating_column].reset_index(drop=True) if args.rating_column in df else None; verified=df[args.verified_column].reset_index(drop=True) if args.verified_column in df else None
 idx=np.arange(len(df)); itr,ite=train_test_split(idx,test_size=.2,random_state=42,stratify=labels if labels.value_counts().min()>=2 else None)
 vec=TfidfVectorizer(ngram_range=(1,2),max_features=25000,stop_words='english',min_df=1); a=vec.fit_transform(texts.iloc[itr]); b=vec.transform(texts.iloc[ite])
 xa=hstack([a,features(texts.iloc[itr].tolist(),ratings.iloc[itr] if ratings is not None else None,verified.iloc[itr] if verified is not None else None)])
 xb=hstack([b,features(texts.iloc[ite].tolist(),ratings.iloc[ite] if ratings is not None else None,verified.iloc[ite] if verified is not None else None)])
 model=RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1); model.fit(xa,labels.iloc[itr]); pred=model.predict(xb)
 pr,re,f1,_=precision_recall_fscore_support(labels.iloc[ite],pred,average='weighted',zero_division=0)
 OUT.mkdir(parents=True,exist_ok=True); dump(vec,OUT/'authenticity_vectorizer.joblib'); dump(model,OUT/'authenticity_model.joblib')
 print(f'Test accuracy: {accuracy_score(labels.iloc[ite],pred):.4f}\nWeighted precision: {pr:.4f}\nWeighted recall: {re:.4f}\nWeighted F1: {f1:.4f}\n'); print(classification_report(labels.iloc[ite],pred,zero_division=0)); print(f'Saved models to {OUT}')
if __name__=='__main__': main()
