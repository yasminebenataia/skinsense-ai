from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Product

# Catalogue FICTIF d'exemple : à remplacer par un vrai catalogue (CSV importé ici).
CATALOG = [
    dict(id="p1", name="Gel nettoyant purifiant", category="Nettoyant", texture="gel", price=18,
         targets=["imperfections", "texture"], skin_types=["oily"], goals=["imperfections", "routine"],
         fragrance_free=True, ingredients=["Acide salicylique", "Glycérine", "Zinc PCA"],
         description="Nettoie en douceur et aide à limiter l'aspect brillant et les imperfections visibles."),
    dict(id="p2", name="Mousse nettoyante douce", category="Nettoyant", texture="fluide", price=22,
         targets=["rougeurs"], skin_types=["all"], goals=["routine", "hydratation"],
         fragrance_free=True, ingredients=["Aloe vera", "Glycérine", "Panthénol"],
         description="Formule douce sans parfum, adaptée aux peaux qui rougissent facilement."),
    dict(id="p3", name="Crème hydratante riche", category="Hydratant", texture="creme", price=35,
         targets=["secheresse"], skin_types=["dry"], goals=["hydratation"],
         fragrance_free=False, ingredients=["Beurre de karité", "Céramides", "Parfum"],
         description="Hydratation intense pour les peaux sèches."),
    dict(id="p4", name="Gel-crème hydratant léger", category="Hydratant", texture="gel", price=28,
         targets=["secheresse", "imperfections"], skin_types=["oily", "normal"], goals=["hydratation", "imperfections"],
         fragrance_free=True, ingredients=["Acide hyaluronique", "Niacinamide", "Glycérine"],
         description="Hydrate sans effet gras, texture légère."),
    dict(id="p5", name="Sérum niacinamide 10 %", category="Sérum", texture="fluide", price=38,
         targets=["imperfections", "texture", "pigmentation"], skin_types=["all"], goals=["imperfections", "teint"],
         fragrance_free=True, ingredients=["Niacinamide", "Zinc PCA", "Acide hyaluronique"],
         description="Cible les imperfections visibles et l'irrégularité de la texture."),
    dict(id="p6", name="Sérum éclat vitamine C", category="Sérum", texture="fluide", price=52,
         targets=["pigmentation"], skin_types=["all"], goals=["teint"],
         fragrance_free=False, ingredients=["Vitamine C", "Vitamine E", "Parfum"],
         description="Aide à uniformiser l'apparence du teint."),
    dict(id="p7", name="Fluide solaire SPF 50", category="Protection solaire", texture="fluide", price=30,
         targets=["pigmentation", "rougeurs"], skin_types=["all"], goals=["teint", "routine"],
         fragrance_free=True, ingredients=["Filtres UVA/UVB", "Vitamine E"],
         description="Protection UV quotidienne, fini léger non gras."),
    dict(id="p8", name="Crème apaisante", category="Hydratant", texture="creme", price=25,
         targets=["rougeurs"], skin_types=["all"], goals=["hydratation", "routine"],
         fragrance_free=True, ingredients=["Centella asiatica", "Panthénol", "Céramides"],
         description="Apaise les zones rouges et renforce la barrière cutanée."),
]


def seed_products(db: Session) -> int:
    if db.scalar(select(func.count()).select_from(Product)):
        return 0
    db.add_all(Product(**p) for p in CATALOG)
    db.commit()
    return len(CATALOG)
