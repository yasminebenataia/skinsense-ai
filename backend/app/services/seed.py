import csv
import hashlib
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..models import Product

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
CSV_PATH = PROJECT_ROOT / "data" / "mhs-bloom-neutral-products.csv"

CATEGORY_MAP = {
    "cleanser": "Nettoyant", "micellar-cleanser": "Nettoyant", "cleansing": "Nettoyant",
    "moisturizer": "Hydratant", "cream": "Hydratant", "balm": "Hydratant",
    "serum": "Sérum", "sunscreen": "Protection solaire", "eye-care": "Soin",
    "lip-care": "Soin", "blemish-care": "Sérum", "hair-care": "Soin",
}

TEXTURE_MAP = {
    "gel": "gel", "cream": "creme", "crème": "creme", "balm": "creme",
    "liquid": "fluide", "lotion": "fluide", "serum": "fluide",
    "oil": "fluide", "foam": "fluide", "mist": "fluide",
}

PRICE_MAP = {"low": 15.0, "mid": 30.0, "premium": 55.0, "high": 75.0}


def _product_id(row: dict) -> str:
    source = "|".join((row.get("product_name", ""), row.get("brand_en", ""), row.get("size", "")))
    return "p-" + hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def _csv_products() -> list[dict]:
    if not CSV_PATH.is_file():
        return []

    products = []
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_category = (row.get("category") or "").strip().lower()
            raw_texture = (row.get("texture") or "").strip().lower()
            concerns = [(part.strip().lower()) for part in (row.get("concerns_addressed") or "").split(";") if part.strip()]
            ingredients = [(part.strip()) for part in (row.get("key_ingredients") or "").split(";") if part.strip()]
            skin_description = (row.get("skin_type") or "").lower()

            targets = set()
            if any(word in concerns for word in ("blemishes", "oiliness", "post-blemish-marks", "blackheads", "enlarged-pores")):
                targets.add("imperfections")
            if any(word in concerns for word in ("redness", "sensitivity", "irritation", "uneven-tone")):
                targets.add("rougeurs")
            if any(word in concerns for word in ("dark-spots", "uneven-tone", "dullness", "post-blemish-marks")):
                targets.add("pigmentation")
            if any(word in concerns for word in ("dryness", "dehydration", "itching")):
                targets.add("secheresse")

            skin_types = set()
            if "dry" in skin_description:
                skin_types.add("dry")
            if "oily" in skin_description:
                skin_types.add("oily")
            if "normal" in skin_description:
                skin_types.add("normal")
            if not skin_types or "all" in skin_description:
                skin_types.add("all")

            goals = set()
            for target in targets:
                if target == "imperfections":
                    goals.update(("imperfections", "routine"))
                elif target == "rougeurs":
                    goals.update(("routine", "hydratation"))
                elif target == "pigmentation":
                    goals.update(("teint", "routine"))
                elif target == "secheresse":
                    goals.add("hydratation")

            name = (row.get("product_name") or "Produit cosmétique").strip()
            brand = (row.get("brand_en") or "").strip()
            category = CATEGORY_MAP.get(raw_category, "Soin")
            texture = TEXTURE_MAP.get(raw_texture, "fluide")
            price = PRICE_MAP.get((row.get("price_band") or "mid").strip().lower(), 30.0)
            description = " | ".join(part for part in (
                brand,
                (row.get("line") or "").strip(),
                (row.get("skin_type") or "").strip(),
            ) if part)

            products.append(dict(
                id=_product_id(row),
                name=name,
                category=category,
                texture=texture,
                price=price,
                targets=list(sorted(targets)),
                skin_types=list(sorted(skin_types)),
                goals=list(sorted(goals)),
                fragrance_free=(row.get("fragrance") or "").strip().lower() in ("fragrance-free", "sans parfum", "none", "free"),
                ingredients=ingredients,
                description=description,
            ))

    return products


def seed_products(db: Session) -> int:
    """Synchronize the database catalogue with the MHS Bloom CSV."""
    catalog = _csv_products()
    if not catalog:
        return 0

    existing = {product.id: product for product in db.scalars(select(Product)).all()}
    incoming_ids = {product["id"] for product in catalog}

    added = 0
    for values in catalog:
        product = existing.get(values["id"])
        if product is None:
            db.add(Product(**values))
            added += 1
        else:
            for field, value in values.items():
                if field != "id":
                    setattr(product, field, value)

    stale_ids = set(existing) - incoming_ids
    if stale_ids:
        db.execute(delete(Product).where(Product.id.in_(stale_ids)))

    db.commit()
    return added


def list_catalog() -> list[dict]:
    return _csv_products()
