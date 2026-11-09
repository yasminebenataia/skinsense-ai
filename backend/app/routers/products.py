from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user
from ..models import Favorite, Product, User
from ..services.recommend import product_to_dict

router = APIRouter(prefix="/api", tags=["produits"])


@router.get("/products")
def list_products(category: str | None = None, db: Session = Depends(get_db)):
    q = select(Product)
    if category:
        q = q.where(Product.category == category)
    return [product_to_dict(p) for p in db.scalars(q)]


@router.get("/favorites")
def list_favorites(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return list(db.scalars(select(Favorite.product_id).where(Favorite.user_id == user.id)))


@router.post("/favorites/{product_id}")
def toggle_favorite(product_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not db.get(Product, product_id):
        raise HTTPException(status_code=404, detail="Produit introuvable")
    fav = db.scalar(select(Favorite).where(Favorite.user_id == user.id, Favorite.product_id == product_id))
    if fav:
        db.delete(fav)
    else:
        db.add(Favorite(user_id=user.id, product_id=product_id))
    db.commit()
    return list(db.scalars(select(Favorite.product_id).where(Favorite.user_id == user.id)))
