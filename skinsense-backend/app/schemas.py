from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    name: str
    email: str


class TokenOut(BaseModel):
    token: str
    user: UserOut


class Preferences(BaseModel):
    goals: list[str] = []
    other: str = ""
    texture: str = ""
    budget: str = ""
    sensitivities: list[str] = []
    avoid: str = ""
    age: str = ""
    sun: str = ""


class SkinTypeOut(BaseModel):
    id: str
    label: str
    confidence: float


class ConcernOut(BaseModel):
    id: str
    label: str
    score: float


class RecommendationOut(BaseModel):
    id: str
    name: str
    category: str
    texture: str
    price: float
    score: float
    reasons: list[str]
    description: str
    ingredients: list[str]


class AnalysisOut(BaseModel):
    id: int
    createdAt: datetime
    skinType: SkinTypeOut
    concerns: list[ConcernOut]
    needs: list[str]
    recommendations: list[RecommendationOut]
    simulated: bool
    notice: str | None = None


class AnalysisSummary(BaseModel):
    id: int
    createdAt: datetime
    skinType: str
    simulated: bool
