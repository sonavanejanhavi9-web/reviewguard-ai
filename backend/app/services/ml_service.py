import json, re, math
from collections import Counter
from pathlib import Path
import numpy as np
from joblib import load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix
from app.core.config import MODEL_DIR

ASPECTS = {
 "Battery": ["battery", "charge", "charging", "backup", "lasts"],
 "Camera": ["camera", "photo", "picture", "video", "lens"],
 "Display": ["display", "screen", "brightness", "resolution"],
 "Performance": ["performance", "processor", "speed", "slow", "lag", "fast"],
 "Heating": ["heating", "hot", "overheat", "temperature"],
 "Sound quality": ["sound", "audio", "speaker", "volume"],
 "Microphone": ["microphone", "mic"],
 "Build & design": ["build", "design", "material", "durable", "plastic"],
 "Price & value": ["price", "value", "cost", "expensive", "cheap", "worth"],
 "Delivery & packaging": ["delivery", "shipping", "package", "packaging", "arrived"],
 "Service": ["service", "support", "customer care", "refund", "return"],
 "Connectivity": ["connectivity", "bluetooth", "wifi", "wi-fi", "connection", "signal"],
 "Software": ["software", "app", "update", "interface", "bug"],
 "Storage": ["storage", "memory", "space"]
}
POS = {"excellent","great","good","love","amazing","perfect","impressive","fast","clear","comfortable","reliable","best","smooth","lasting","worth","beautiful","easy","recommend","satisfied","fantastic","works","helpful","durable","bright"}
NEG = {"bad","poor","terrible","awful","disappointing","hate","worst","slow","broken","defective","issue","problem","fail","failed","waste","uncomfortable","cheaply","overheat","lag","noisy","weak","return","annoying","useless","not","never"}
PROMO = ["buy now", "must buy", "best product ever", "100% guaranteed", "life changing", "five stars", "highly recommend to everyone", "limited offer"]

class ReviewIntelligence:
    def __init__(self):
        self.sent_vec = self.sent_model = self.auth_vec = self.auth_model = None
        try:
            self.sent_vec = load(MODEL_DIR / "sentiment_vectorizer.joblib"); self.sent_model = load(MODEL_DIR / "sentiment_model.joblib")
        except Exception: pass
        try:
            self.auth_vec = load(MODEL_DIR / "authenticity_vectorizer.joblib"); self.auth_model = load(MODEL_DIR / "authenticity_model.joblib")
        except Exception: pass
    @property
    def mode(self):
        if self.sent_model is not None and self.auth_model is not None: return "Trained ML"
        if self.sent_model is not None or self.auth_model is not None: return "Hybrid Mode"
        return "Demo Model"
    def sentiment(self, text):
        cleaned = self.clean(text)
        if self.sent_model is not None and self.sent_vec is not None:
            x = self.sent_vec.transform([cleaned]); pred = str(self.sent_model.predict(x)[0]).lower()
            proba = self.sent_model.predict_proba(x)[0] if hasattr(self.sent_model, "predict_proba") else None
            conf = float(max(proba)) if proba is not None else .7
            if pred not in ("positive", "neutral", "negative"): pred = "neutral"
            return pred.title(), round(conf, 4)
        words = re.findall(r"[a-z']+", cleaned); pos = sum(w in POS for w in words); neg = sum(w in NEG for w in words)
        # Negation adjusts the nearest following polarity term.
        for i, w in enumerate(words[:-1]):
            if w in {"not", "never", "hardly"}:
                if words[i+1] in POS: neg += 1; pos = max(0, pos-1)
                elif words[i+1] in NEG: pos += 1; neg = max(0, neg-1)
        if pos - neg >= 2: label = "Positive"
        elif neg - pos >= 2: label = "Negative"
        elif pos and neg and abs(pos-neg) <= 1: label = "Mixed"
        elif pos > neg: label = "Positive"
        elif neg > pos: label = "Negative"
        else: label = "Neutral"
        confidence = min(.94, .52 + abs(pos-neg)*.09 + min(len(words), 30)*.003)
        return label, round(confidence, 4)
    @staticmethod
    def clean(text): return re.sub(r"\s+", " ", str(text).lower()).strip()
    def aspects(self, text):
        low = self.clean(text); results=[]
        for aspect, terms in ASPECTS.items():
            hits=[]
            for term in terms:
                for m in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", low): hits.append((m.start(), m.end(), term))
            if not hits: continue
            scores=[]
            # Clause boundaries prevent sentiment for a neighbouring aspect from leaking across "but"/commas.
            clauses=[]; cursor=0
            for boundary in re.finditer(r"[,;.!?]|\b(?:but|however|although|yet|whereas)\b", low):
                clauses.append((cursor,boundary.start(),low[cursor:boundary.start()])); cursor=boundary.end()
            clauses.append((cursor,len(low),low[cursor:]))
            for start,end,term in hits:
                clause=next((part for left,right,part in clauses if left <= start < right), low[max(0,start-45):min(len(low),end+45)])
                words=re.findall(r"[a-z']+", clause)
                p=sum(w in POS for w in words); n=sum(w in NEG for w in words)
                # Local negation flips polarity words in the same clause.
                for j,w in enumerate(words[:-1]):
                    if w in {"not","never","hardly"}:
                        if words[j+1] in POS: n+=1; p=max(0,p-1)
                        elif words[j+1] in NEG: p+=1; n=max(0,n-1)
                scores.append(p-n)
            score=sum(scores)
            sentiment="Positive" if score>0 else "Negative" if score<0 else "Neutral"
            results.append({"aspect":aspect,"sentiment":sentiment,"mentions":len(hits)})
        return results
    def authenticity_probability(self, text, rating, sentiment, verified=None):
        if self.auth_model is not None and self.auth_vec is not None:
            try:
                vec=self.auth_vec.transform([self.clean(text)])
                extra=csr_matrix([self.linguistic_features(text, rating, sentiment, verified)])
                x=hstack([vec,extra])
                probs=self.auth_model.predict_proba(x)[0]; classes=[str(c).lower() for c in self.auth_model.classes_]
                idx=next((i for i,c in enumerate(classes) if c in ("fake","suspicious","1","true")), None)
                if idx is None: idx=1 if len(probs)>1 else 0
                return float(probs[idx])
            except Exception: pass
        # Transparent demo heuristic, not a trained classifier.
        words=re.findall(r"[a-z']+", str(text).lower()); low=str(text).lower(); risk=0.12
        if len(words)<7: risk+=.16
        if len(words)>0 and len(set(words))/len(words)<.55: risk+=.18
        if sum(low.count(p) for p in PROMO)>=1: risk+=.24
        if len(re.findall(r"!{2,}|\?{2,}|\.{3,}", text))>0: risk+=.08
        if len(re.findall(r"[A-Z]", text)) > max(8, len(text)*.35): risk+=.1
        mismatch=(rating>=4 and sentiment=="Negative") or (rating<=2 and sentiment=="Positive")
        if mismatch: risk+=.2
        if verified is True: risk-=.08
        return float(max(.03,min(.95,risk)))
    @staticmethod
    def linguistic_features(text, rating, sentiment, verified):
        s=str(text); words=re.findall(r"\b\w+\b",s); low=s.lower()
        promo=sum(low.count(p) for p in PROMO)
        mismatch=int((rating>=4 and sentiment=="Negative") or (rating<=2 and sentiment=="Positive"))
        return [len(s),len(words),len(set(w.lower() for w in words))/(len(words) or 1),s.count("!"),sum(c.isupper() for c in s)/(len(s) or 1),promo,int(verified is True),mismatch]
    def analyze(self, text, rating, verified=None, duplicate_similarity=None, temporal_anomaly=False):
        sentiment, conf=self.sentiment(text); aspects=self.aspects(text)
        probability=self.authenticity_probability(text,rating,sentiment,verified)
        signals=[]; weighted=[]
        def add(name, risk, weight, detail):
            signals.append({"name":name,"detail":detail,"risk":round(float(risk),3)})
            weighted.append((float(risk),weight))
        words=re.findall(r"\b\w+\b",str(text)); low=str(text).lower()
        if len(words)<7: add("Very short review",.7,.8,"The review contains fewer than 7 words.")
        if words and len(set(w.lower() for w in words))/len(words)<.55: add("Repetitive wording",.75,1.0,"Word diversity is low compared with the review length.")
        promo_hits=[p for p in PROMO if p in low]
        if promo_hits: add("Promotional language",.85,1.0,"Promotional phrase detected: “"+promo_hits[0]+"”.")
        mismatch=(rating>=4 and sentiment=="Negative") or (rating<=2 and sentiment=="Positive")
        if mismatch: add("Rating–sentiment mismatch",.8,1.2,f"A {rating:g}-star rating conflicts with {sentiment.lower()} wording.")
        if duplicate_similarity is not None and duplicate_similarity>=.82: add("Highly similar review",min(.95,duplicate_similarity),1.25,f"Text similarity to another review is {duplicate_similarity:.0%}; similarity alone does not prove fakery.")
        if verified is not None: add("Purchase verification",.12 if verified else .45,.5,"Verified purchase provides a modest positive signal." if verified else "This review is not marked as a verified purchase.")
        if temporal_anomaly: add("Unusual review timing",.7,.8,"The review date falls within a detected high-volume review burst.")
        add("Authenticity model",probability,1.5,"Demo heuristic estimate." if self.auth_model is None else "Probability estimated by the trained authenticity classifier.")
        # Weighted risk average; score is a deterministic transformation of observed signals.
        risk=sum(r*w for r,w in weighted)/sum(w for _,w in weighted) if weighted else probability
        trust=max(0,min(100,round((1-risk)*100)))
        authenticity="Likely Genuine" if trust>=72 else "Suspicious" if trust>=42 else "Likely Fake"
        return {"sentiment":sentiment,"sentiment_confidence":conf,"aspects":aspects,"fake_probability":round(probability,4),"trust_score":trust,"authenticity":authenticity,"signals":signals,"model_mode":self.mode}

def best_duplicate(text, prior_texts):
    prior=[(rid, t) for rid,t in prior_texts if t and text]
    if not prior: return None, None
    corpus=[text]+[t for _,t in prior]
    try:
        matrix=TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=12000).fit_transform(corpus)
        sims=cosine_similarity(matrix[0:1],matrix[1:]).ravel(); i=int(np.argmax(sims))
        return (prior[i][0],float(sims[i])) if sims[i]>=.72 else (None,None)
    except ValueError: return None,None
