"""Moteur de recommandation (rule-based + score pondéré).

Score = 40 % caractéristiques détectées + 25 % préférences + 20 % produit + 15 % budget.
Le score est un indice de correspondance cosmétique, pas une garantie médicale.
"""
from ..models import Product

BUDGET_RANGES = {"low": (0, 20), "mid": (20, 40), "high": (40, float("inf"))}


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def derive_needs(concerns: list[dict]) -> list[str]:
    s = {c["id"]: c["score"] for c in concerns}
    needs = ["hydratation", "protection solaire"]
    if s.get("imperfections", 0) >= 0.33 or s.get("texture", 0) >= 0.5:
        needs.insert(0, "nettoyage doux")
    if s.get("imperfections", 0) >= 0.33:
        needs.append("soin ciblant les imperfections")
    if s.get("rougeurs", 0) >= 0.33:
        needs.append("apaisement des rougeurs")
    if s.get("pigmentation", 0) >= 0.33:
        needs.append("uniformisation du teint")
    return needs


def _need_category(need: str) -> str:
    return {"nettoyage doux": "Nettoyant", "hydratation": "Hydratant", "protection solaire": "Protection solaire"}.get(need, "Sérum")


def product_to_dict(p: Product) -> dict:
    return dict(
        id=p.id, name=p.name, category=p.category, texture=p.texture, price=p.price, targets=p.targets,
        skin_types=p.skin_types, goals=p.goals, fragrance_free=p.fragrance_free,
        ingredients=p.ingredients, description=p.description,
    )


def recommend(concerns: list[dict], skin_type: dict, prefs: dict, products: list[dict], limit: int = 6) -> list[dict]:
    avoid = [a.strip().lower() for a in (prefs.get("avoid") or "").split(",") if a.strip()]
    needs = derive_needs(concerns)
    need_cats = {_need_category(n) for n in needs}
    lo, hi = BUDGET_RANGES.get(prefs.get("budget"), (0, float("inf")))
    sens = prefs.get("sensitivities") or []
    gentle = "sensible" in sens or "sans_parfum" in sens
    goals = prefs.get("goals") or []
    texture = prefs.get("texture") or ""
    by_id = {c["id"]: c for c in concerns}

    out = []
    for p in products:
        if any(a in ing.lower() for a in avoid for ing in p["ingredients"]):
            continue
        reasons: list[str] = []

        # 40 % : caractéristiques détectées
        matched = [by_id[t] for t in p["targets"] if t in by_id]
        best = max(matched, key=lambda c: c["score"], default=None)
        target_score = best["score"] if best else 0.0
        type_match = "all" in p["skin_types"] or skin_type["id"] in p["skin_types"]
        detected = 0.7 * target_score + 0.3 * (1.0 if type_match else 0.3)
        if best and best["score"] >= 0.33:
            reasons.append(f"Cible : {best['label'].lower()}")
        if type_match and "all" not in p["skin_types"]:
            reasons.append(f"Adapté à votre type de peau ({skin_type['label'].lower()})")

        # 25 % : préférences utilisateur
        tex_ok = not texture or p["texture"] == texture
        goal_ok = not goals or any(g in goals for g in p["goals"])
        pref = (0.5 if tex_ok else 0) + (0.5 if goal_ok else 0)
        if texture and tex_ok:
            reasons.append("Texture souhaitée")
        if goals and goal_ok:
            reasons.append("Correspond à votre objectif")

        # 20 % : caractéristiques du produit
        prod = 1.0 if p["category"] in need_cats else 0.4
        if gentle:
            if p["fragrance_free"]:
                reasons.append("Sans parfum")
            else:
                prod -= 0.3
        if p["category"] in need_cats:
            reasons.append("Catégorie adaptée à vos besoins")

        # 15 % : budget
        dist = lo - p["price"] if p["price"] < lo else (p["price"] - hi if p["price"] > hi else 0)
        budget = _clamp(1 - dist / 20) if prefs.get("budget") else 1.0
        if prefs.get("budget") and dist == 0:
            reasons.append("Dans votre budget")

        score = 0.4 * detected + 0.25 * pref + 0.2 * _clamp(prod) + 0.15 * budget
        out.append({**p, "score": round(_clamp(score), 4), "reasons": reasons})

    out.sort(key=lambda r: r["score"], reverse=True)
    keep = ("id", "name", "category", "texture", "price", "score", "reasons", "description", "ingredients")
    return [{k: r[k] for k in keep} for r in out[:limit]]
