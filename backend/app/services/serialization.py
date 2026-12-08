import json

def review_dict(review):
    a=review.analysis
    return {"id":review.id,"product_name":review.product.name if review.product else "Unknown product","review_text":review.review_text,"rating":review.rating,"verified_purchase":review.verified_purchase,"review_date":review.review_date.isoformat() if review.review_date else None,"created_at":review.created_at.isoformat() if review.created_at else None,"sentiment":a.sentiment if a else None,"sentiment_confidence":a.sentiment_confidence if a else None,"authenticity":a.authenticity if a else None,"fake_probability":a.fake_probability if a else None,"trust_score":a.trust_score if a else None,"aspects":json.loads(a.aspects_json or "[]") if a else [],"signals":json.loads(a.signals_json or "[]") if a else [],"duplicate_similarity":a.duplicate_similarity if a else None,"model_mode":a.model_mode if a else "Demo Model"}
