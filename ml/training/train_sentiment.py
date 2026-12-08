"""Train sentiment TF-IDF + Logistic Regression from a labelled CSV.
Default columns: review_text, sentiment. Override with --text-column and --label-column.
Place a CSV in ml/datasets/sentiment/ or pass --csv PATH.
"""
import argparse, sys
from pathlib import Path
import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'ml'/'models'; DATA=ROOT/'ml'/'datasets'/'sentiment'
def main():
 p=argparse.ArgumentParser(); p.add_argument('--csv'); p.add_argument('--text-column',default='review_text'); p.add_argument('--label-column',default='sentiment'); args=p.parse_args()
 files=[Path(args.csv)] if args.csv else sorted(DATA.glob('*.csv'))
 if not files: sys.exit(f'No sentiment CSV found in {DATA}. Add labelled review_text/sentiment data or pass --csv.')
 df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True); df.columns=[str(c).strip() for c in df.columns]
 if args.text_column not in df or args.label_column not in df: sys.exit(f'Required columns: {args.text_column}, {args.label_column}. Found: {list(df.columns)}')
 df=df[[args.text_column,args.label_column]].dropna(); df[args.text_column]=df[args.text_column].astype(str); df[args.label_column]=df[args.label_column].astype(str).str.strip().str.lower()
 df=df[df[args.label_column].isin(['positive','neutral','negative'])]
 if len(df)<12 or df[args.label_column].nunique()<2: sys.exit('Need at least 12 rows and at least two labels among positive/neutral/negative.')
 xtr,xte,ytr,yte=train_test_split(df[args.text_column],df[args.label_column],test_size=.2,random_state=42,stratify=df[args.label_column] if df[args.label_column].value_counts().min()>=2 else None)
 vec=TfidfVectorizer(ngram_range=(1,2),max_features=30000,stop_words='english',min_df=1); a=vec.fit_transform(xtr); b=vec.transform(xte)
 model=LogisticRegression(max_iter=1200,class_weight='balanced'); model.fit(a,ytr); pred=model.predict(b)
 pr,re,f1,_=precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
 OUT.mkdir(parents=True,exist_ok=True); dump(vec,OUT/'sentiment_vectorizer.joblib'); dump(model,OUT/'sentiment_model.joblib')
 print(f'Test accuracy: {accuracy_score(yte,pred):.4f}\nWeighted precision: {pr:.4f}\nWeighted recall: {re:.4f}\nWeighted F1: {f1:.4f}\n'); print(classification_report(yte,pred,zero_division=0)); print(f'Saved models to {OUT}')
if __name__=='__main__': main()
