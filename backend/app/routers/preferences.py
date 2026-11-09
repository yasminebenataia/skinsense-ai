from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user
from ..models import User, UserPreference
from ..schemas import Preferences

router = APIRouter(prefix="/api/preferences", tags=["préférences"])


@router.get("", response_model=Preferences)
def get_preferences(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(UserPreference, user.id)
    return Preferences(**(row.data if row else {}))


@router.put("", response_model=Preferences)
def put_preferences(prefs: Preferences, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(UserPreference, user.id)
    if row:
        row.data = prefs.model_dump()
    else:
        db.add(UserPreference(user_id=user.id, data=prefs.model_dump()))
    db.commit()
    return prefs
