import csv, io, json, statistics
from collections import Counter, defaultdict
from datetime import datetime, date
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import desc
from app.database.session import get_db
from app.core.security import get_current_user
from app.models.models import User, Product, AnalysisSession, Review, ReviewAnalysis, Feedback, AnomalyEvent
from app.schemas.schemas import ReviewIn, FeedbackIn
from app.services.ml_service import ReviewIntelligence, best_duplicate
from app.services.serialization import review_dict
router=APIRouter(prefix="/api",tags=["Review intelligence"])
intel=ReviewIntelligence()

def get_product(db,name):
    name=(name or "Unspecified product").strip()[:255]
    p=db.query(Product).filter(Product.name.ilike(name)).first()
    if not p: p=Product(name=name); db.add(p); db.flush()
    return p

def save_review(db,user,product_name,text,rating,verified=None,review_date=None,session_id=None,reviewer_id=None,duplicate_similarity=None,temporal_anomaly=False):
    product=get_product(db,product_name)
    dateval=review_date
    if isinstance(dateval,str):
        try: dateval=datetime.fromisoformat(dateval.replace("Z","+00:00")).replace(tzinfo=None)
        except ValueError: dateval=None
    elif isinstance(dateval, date) and not isinstance(dateval, datetime):
        dateval=datetime.combine(dateval, datetime.min.time())
    prior=db.query(Review.id,Review.review_text).filter(Review.user_id==user.id).order_by(desc(Review.id)).limit(500).all()
    if duplicate_similarity is None:
        other_id,sim=best_duplicate(text,[(r.id,r.review_text) for r in prior if r.review_text!=text])
        duplicate_similarity=sim
    result=intel.analyze(text,float(rating),verified,duplicate_similarity,temporal_anomaly)
    review=Review(user_id=user.id,product_id=product.id,session_id=session_id,review_text=text,rating=float(rating),verified_purchase=verified,review_date=dateval,reviewer_id=str(reviewer_id) if reviewer_id else None)
    db.add(review); db.flush()
    analysis=ReviewAnalysis(review_id=review.id,sentiment=result["sentiment"],sentiment_confidence=result["sentiment_confidence"],authenticity=result["authenticity"],fake_probability=result["fake_probability"],trust_score=result["trust_score"],aspects_json=json.dumps(result["aspects"]),signals_json=json.dumps(result["signals"]),duplicate_similarity=duplicate_similarity,model_mode=result["model_mode"])
    db.add(analysis)
    session_source=db.get(AnalysisSession,session_id).source if session_id and db.get(AnalysisSession,session_id) else None
    for sig in result["signals"]:
        if sig["name"] == "Highly similar review" and session_source == "dataset":
            continue  # Batch duplicates are logged below with both review IDs/CSV row numbers.
        if sig["name"] in ("Highly similar review","Rating–sentiment mismatch","Unusual review timing") or (sig["name"]=="Authenticity model" and sig["risk"]>=.65):
            db.add(AnomalyEvent(user_id=user.id,review_id=review.id,session_id=session_id,anomaly_type=sig["name"],severity="High" if sig["risk"]>=.8 else "Medium" if sig["risk"]>=.55 else "Low",description=sig["detail"],details_json=json.dumps(sig)))
    db.flush(); return review,result

@router.post("/reviews/analyze")
def analyze_review(data:ReviewIn,db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    session=AnalysisSession(user_id=user.id,source="single",review_count=0); db.add(session); db.flush()
    review,result=save_review(db,user,data.product_name,data.review_text,data.rating,data.verified_purchase,data.review_date,session.id)
    session.review_count=1; db.commit(); db.refresh(review)
    review=db.query(Review).options(joinedload(Review.product),joinedload(Review.analysis)).get(review.id)
    return {"review":review_dict(review),"analysis":result,"session_id":session.id}

@router.post("/reviews/feedback")
def feedback(data:FeedbackIn,db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    review=db.query(Review).filter_by(id=data.review_id,user_id=user.id).first()
    if not review: raise HTTPException(404,"Review not found.")
    row=Feedback(user_id=user.id,review_id=data.review_id,helpful=data.helpful,comment=data.comment); db.add(row); db.commit()
    return {"message":"Feedback submitted.","id":row.id}

@router.post("/datasets/analyze")
async def analyze_dataset(file:UploadFile=File(...),db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a .csv file.")
    raw=await file.read()
    if len(raw)>12*1024*1024: raise HTTPException(413,"CSV must be smaller than 12 MB.")
    try:
        import pandas as pd
        frame=pd.read_csv(io.BytesIO(raw))
    except Exception as e: raise HTTPException(400,f"Could not read CSV: {e}")
    frame.columns=[str(c).strip().lower() for c in frame.columns]
    if not {"review_text","rating"}.issubset(frame.columns): raise HTTPException(400,"CSV requires columns named review_text and rating. Optional: product_name, review_date, verified_purchase, reviewer_id.")
    frame=frame.dropna(subset=["review_text","rating"])
    if frame.empty: raise HTTPException(400,"No rows with both review_text and rating were found.")
    if len(frame)>5000: raise HTTPException(400,"Maximum 5,000 reviews per upload.")
    try:
        frame["rating"]=frame["rating"].astype(float)
        if ((frame.rating<1)|(frame.rating>5)).any(): raise ValueError()
    except Exception: raise HTTPException(400,"Rating values must be numeric and between 1 and 5.")
    if "review_date" in frame:
        dates=pd.to_datetime(frame.review_date,errors="coerce").dt.date
        counts=dates.dropna().value_counts(); vals=list(counts.values)
        baseline=statistics.mean(vals) if vals else 0; sd=statistics.pstdev(vals) if len(vals)>1 else 0
        burst_dates={str(day) for day,count in counts.items() if count>=max(8,baseline+2*sd) and count>baseline*1.8}
    else: burst_dates=set()
    session=AnalysisSession(user_id=user.id,source="dataset",filename=file.filename[:255],review_count=0); db.add(session); db.flush()
    # Batch similarity matrix; find each review's highest-similarity other review.
    texts=frame.review_text.astype(str).tolist(); duplicate_pairs={}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        mat=TfidfVectorizer(ngram_range=(1,2),max_features=12000).fit_transform(texts)
        sims=cosine_similarity(mat)
        for i in range(len(texts)):
            sims[i,i]=0; j=int(sims[i].argmax()); score=float(sims[i,j])
            if score>=.72: duplicate_pairs[i]=(j,score)
    except Exception: pass
    created=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        def truth(v):
            if v is None or str(v).strip().lower() in ("","nan","none"): return None
            return str(v).strip().lower() in ("true","1","yes","y","verified")
        d=None
        if "review_date" in frame and str(row.get("review_date","")) not in ("nan","NaT","None",""):
            try: d=pd.to_datetime(row["review_date"],errors="raise").date()
            except Exception: d=None
        is_burst=str(d) in burst_dates if d else False
        name=str(row.get("product_name","Uploaded dataset product"))
        review,result=save_review(db,user,name,texts[i],float(row.rating),truth(row.get("verified_purchase")),d,session.id,row.get("reviewer_id"),duplicate_pairs.get(i,(None,None))[1],is_burst)
        created.append(review)
    # Store one anomaly per unique highly-similar pair, including the actual saved review IDs.
    seen_pairs=set()
    for i,(j,score) in duplicate_pairs.items():
        pair=tuple(sorted((i,j)))
        if score < .82 or pair in seen_pairs: continue
        seen_pairs.add(pair)
        db.add(AnomalyEvent(user_id=user.id,session_id=session.id,review_id=created[i].id,anomaly_type="Highly similar review",severity="High" if score>=.9 else "Medium",description=f"Reviews #{created[i].id} (CSV row {i+2}) and #{created[j].id} (CSV row {j+2}) have {score:.0%} TF-IDF cosine similarity. Similarity alone does not prove either review is fake.",details_json=json.dumps({"review_a_id":created[i].id,"review_b_id":created[j].id,"row_a":i+2,"row_b":j+2,"similarity":score})))
    session.review_count=len(created)
    for day in burst_dates:
        dayrows=frame[pd.to_datetime(frame.review_date,errors="coerce").dt.date.astype(str)==day]
        db.add(AnomalyEvent(user_id=user.id,session_id=session.id,anomaly_type="Review burst",severity="High",description=f"Unusual activity: {len(dayrows)} reviews on {day}, compared with a baseline of {statistics.mean(list(frame.groupby(pd.to_datetime(frame.review_date,errors='coerce').dt.date).size().values)):.1f} reviews/day.",details_json=json.dumps({"date":day,"count":len(dayrows)})))
    db.commit()
    return {"session_id":session.id,"filename":file.filename,"processed":len(created),"insights":dashboard_data(db,user.id,session.id),"message":f"Successfully analyzed {len(created)} reviews."}

def dashboard_data(db,user_id,session_id=None):
    q=db.query(Review).options(joinedload(Review.product),joinedload(Review.analysis)).filter(Review.user_id==user_id)
    if session_id: q=q.filter(Review.session_id==session_id)
    reviews=q.order_by(desc(Review.created_at)).all(); analyzed=[r for r in reviews if r.analysis]
    sentiments=Counter(r.analysis.sentiment for r in analyzed); auth=Counter(r.analysis.authenticity for r in analyzed); ratings=Counter(str(int(r.rating)) if r.rating.is_integer() else str(r.rating) for r in reviews)
    aspect_scores=Counter(); aspect_positive=Counter(); aspect_negative=Counter()
    for r in analyzed:
        for a in json.loads(r.analysis.aspects_json or "[]"):
            aspect_scores[a["aspect"]]+=1
            if a["sentiment"]=="Positive": aspect_positive[a["aspect"]]+=1
            if a["sentiment"]=="Negative": aspect_negative[a["aspect"]]+=1
    n=len(analyzed); pct=lambda x: round(100*x/n,1) if n else 0
    return {"total_reviews":len(reviews),"positive_reviews":sentiments["Positive"],"neutral_reviews":sentiments["Neutral"],"negative_reviews":sentiments["Negative"],"suspicious_reviews":sum(auth[k] for k in ("Suspicious","Likely Fake")),"average_trust_score":round(sum(r.analysis.trust_score for r in analyzed)/n,1) if n else None,"sentiment_distribution":[{"name":k,"value":v} for k,v in [("Positive",sentiments["Positive"]),("Neutral",sentiments["Neutral"]),("Negative",sentiments["Negative"]),("Mixed",sentiments["Mixed"])] if v],"authenticity_distribution":[{"name":k,"value":v} for k,v in auth.items()],"rating_distribution":[{"name":k+" star","value":v} for k,v in sorted(ratings.items())],"timeline":timeline(reviews),"top_praised_aspects":[{"name":k,"count":v} for k,v in aspect_positive.most_common(5)],"top_criticized_aspects":[{"name":k,"count":v} for k,v in aspect_negative.most_common(5)],"recent_suspicious":[review_dict(r) for r in analyzed if r.analysis.trust_score<55][:5],"recent_analyses":[review_dict(r) for r in analyzed[:8]],"model_mode":intel.mode,"empty":n==0}

def timeline(reviews):
    counts=Counter((r.review_date.date() if isinstance(r.review_date,datetime) else r.review_date).isoformat() if r.review_date else r.created_at.date().isoformat() for r in reviews)
    return [{"date":k,"reviews":v} for k,v in sorted(counts.items())[-30:]]

@router.get("/dashboard")
def dashboard(db:Session=Depends(get_db),user:User=Depends(get_current_user)): return dashboard_data(db,user.id)
@router.get("/history")
def history(sentiment:str|None=None,authenticity:str|None=None,rating:float|None=None,limit:int=100,db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    q=db.query(Review).options(joinedload(Review.product),joinedload(Review.analysis)).filter(Review.user_id==user.id)
    if rating is not None: q=q.filter(Review.rating==rating)
    if sentiment: q=q.join(ReviewAnalysis).filter(ReviewAnalysis.sentiment==sentiment)
    if authenticity: q=q.join(ReviewAnalysis).filter(ReviewAnalysis.authenticity==authenticity)
    return {"items":[review_dict(r) for r in q.order_by(desc(Review.created_at)).limit(max(1,min(limit,500))).all()]}
@router.get("/reviews/{review_id}")
def review_detail(review_id:int,db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    r=db.query(Review).options(joinedload(Review.product),joinedload(Review.analysis)).filter_by(id=review_id,user_id=user.id).first()
    if not r: raise HTTPException(404,"Review not found.")
    return review_dict(r)
@router.get("/anomalies")
def anomalies(db:Session=Depends(get_db),user:User=Depends(get_current_user)):
    events=db.query(AnomalyEvent).filter_by(user_id=user.id).order_by(desc(AnomalyEvent.created_at)).limit(300).all()
    items=[{"id":e.id,"review_id":e.review_id,"type":e.anomaly_type,"severity":e.severity,"description":e.description,"created_at":e.created_at.isoformat()} for e in events]
    # Possible duplicates are included even when no event was persisted for the less risky match.
    return {"items":items,"count":len(items)}
@router.get("/models/status")
def model_status(user:User=Depends(get_current_user)):
    from app.core.config import MODEL_DIR
    return {"mode":intel.mode,"sentiment_trained":(MODEL_DIR/"sentiment_model.joblib").exists(),"authenticity_trained":(MODEL_DIR/"authenticity_model.joblib").exists(),"message":"Trained ML models loaded." if intel.mode=="Trained ML" else "Demo Model active. Train and place both model files to use trained ML predictions."}
