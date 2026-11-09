from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user
from ..models import User
from ..schemas import ProfileUpdate, UserOut
from ..security import hash_password, verify_password
from ..services.avatar import delete_avatar, save_avatar
from .auth import user_out

router = APIRouter(prefix="/api/profile", tags=["profil"])


@router.get("", response_model=UserOut)
def get_profile(user: User = Depends(get_current_user)):
    return user_out(user)


@router.put("", response_model=UserOut)
def update_profile(data: ProfileUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Mot de passe : vérifié avant toute modification, pour ne rien enregistrer en cas d'erreur
    if data.new_password:
        if not data.current_password or not verify_password(data.current_password, user.hashed_password):
            raise HTTPException(status_code=400, detail="Mot de passe actuel incorrect.")
        user.hashed_password = hash_password(data.new_password)

    user.name = data.name
    if data.bio is not None:
        user.bio = data.bio or None
    db.commit()
    return user_out(user)


@router.post("/avatar", response_model=UserOut)
def upload_avatar(
    file: UploadFile = File(...), user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    new_name = save_avatar(file, user.id)
    old_name = user.avatar_path
    user.avatar_path = new_name
    db.commit()
    delete_avatar(old_name)  # supprime l'ancienne photo une fois la nouvelle enregistrée
    return user_out(user)


@router.delete("/avatar", response_model=UserOut)
def remove_avatar(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    old_name = user.avatar_path
    user.avatar_path = None
    db.commit()
    delete_avatar(old_name)
    return user_out(user)