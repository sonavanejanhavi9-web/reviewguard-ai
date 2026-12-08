"""Local JWT authentication. Uses bcrypt via Passlib when installed; secure stdlib fallback keeps offline demos testable."""
import base64, hashlib, hmac, json, secrets
from datetime import datetime, timedelta, timezone
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from app.core.config import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_MINUTES
from app.database.session import get_db
from app.models.models import User

try:
    from passlib.context import CryptContext
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
except ImportError:  # Only used in offline/minimal environments; installed requirements use bcrypt.
    pwd_context = None
try:
    from jose import jwt, JWTError
except ImportError:  # Minimal HS256 implementation; same JWT format and signature verification.
    class JWTError(Exception): pass
    class _JWT:
        @staticmethod
        def encode(payload, key, algorithm="HS256"):
            if algorithm != "HS256": raise JWTError("Unsupported algorithm")
            def enc(value): return base64.urlsafe_b64encode(value).rstrip(b"=").decode()
            head=enc(json.dumps({"alg":"HS256","typ":"JWT"},separators=(",",":")).encode())
            body=enc(json.dumps(payload,separators=(",",":")).encode()); msg=f"{head}.{body}"
            sig=enc(hmac.new(key.encode(),msg.encode(),hashlib.sha256).digest())
            return f"{msg}.{sig}"
        @staticmethod
        def decode(token, key, algorithms=None):
            try:
                head,body,sig=token.split("."); msg=f"{head}.{body}"
                expected=base64.urlsafe_b64encode(hmac.new(key.encode(),msg.encode(),hashlib.sha256).digest()).rstrip(b"=").decode()
                if not hmac.compare_digest(sig,expected): raise JWTError("Bad signature")
                def dec(v): return base64.urlsafe_b64decode(v+"="*((4-len(v)%4)%4))
                header=json.loads(dec(head)); data=json.loads(dec(body))
                if header.get("alg")!="HS256" or (algorithms and "HS256" not in algorithms): raise JWTError("Bad algorithm")
                if float(data.get("exp",0)) < datetime.now(timezone.utc).timestamp(): raise JWTError("Expired token")
                return data
            except JWTError: raise
            except Exception as e: raise JWTError("Invalid token") from e
    jwt = _JWT()

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")
def hash_password(password: str) -> str:
    if pwd_context is not None: return pwd_context.hash(password)
    salt=secrets.token_bytes(16); digest=hashlib.pbkdf2_hmac("sha256",password.encode(),salt,310000)
    return "pbkdf2_sha256$"+base64.urlsafe_b64encode(salt).decode()+"$"+base64.urlsafe_b64encode(digest).decode()
def verify_password(password: str, hashed: str) -> bool:
    if hashed.startswith("pbkdf2_sha256$"):
        try:
            _,salt,digest=hashed.split("$"); actual=hashlib.pbkdf2_hmac("sha256",password.encode(),base64.urlsafe_b64decode(salt),310000)
            return hmac.compare_digest(base64.urlsafe_b64encode(actual).decode(),digest)
        except Exception: return False
    return pwd_context.verify(password, hashed) if pwd_context is not None else False
def create_access_token(user_id: int) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    return jwt.encode({"sub": str(user_id), "exp": exp.timestamp()}, SECRET_KEY, algorithm=ALGORITHM)
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    exc = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired login. Please sign in again.", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM]); uid = int(payload.get("sub", "0"))
    except (JWTError, ValueError): raise exc
    user = db.get(User, uid)
    if not user: raise exc
    return user
