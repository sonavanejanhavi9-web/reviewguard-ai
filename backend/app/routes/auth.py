from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.models import User
from app.schemas.schemas import RegisterIn, LoginIn
from app.core.security import hash_password, verify_password, create_access_token, get_current_user
router=APIRouter(prefix="/auth",tags=["Authentication"])
@router.post("/register")
def register(data:RegisterIn,db:Session=Depends(get_db)):
    email=data.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]: raise HTTPException(400,"Enter a valid email address.")
    if db.query(User).filter_by(email=email).first(): raise HTTPException(409,"An account with this email already exists.")
    user=User(email=email,password_hash=hash_password(data.password)); db.add(user); db.commit(); db.refresh(user)
    return {"access_token":create_access_token(user.id),"token_type":"bearer","user":{"id":user.id,"email":user.email}}
@router.post("/login")
def login(data:LoginIn,db:Session=Depends(get_db)):
    user=db.query(User).filter_by(email=data.email.strip().lower()).first()
    if not user or not verify_password(data.password,user.password_hash): raise HTTPException(401,"Incorrect email or password.")
    return {"access_token":create_access_token(user.id),"token_type":"bearer","user":{"id":user.id,"email":user.email}}
@router.get("/me")
def me(user:User=Depends(get_current_user)): return {"id":user.id,"email":user.email}
