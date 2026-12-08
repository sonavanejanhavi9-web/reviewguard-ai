from pydantic import BaseModel, Field
from datetime import date
from typing import Optional
class RegisterIn(BaseModel): email: str; password: str = Field(min_length=8, max_length=128)
class LoginIn(BaseModel): email: str; password: str
class ReviewIn(BaseModel): product_name: str = Field(min_length=1,max_length=255); review_text: str = Field(min_length=3,max_length=12000); rating: float = Field(ge=1,le=5); verified_purchase: Optional[bool] = None; review_date: Optional[date] = None
class FeedbackIn(BaseModel): review_id: int; helpful: bool; comment: Optional[str] = Field(default=None,max_length=2000)
