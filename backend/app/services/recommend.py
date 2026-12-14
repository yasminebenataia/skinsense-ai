import json
import logging

from ..config import settings
from ..models import Product

log = logging.getLogger("skinsense.recommend")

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


def product_to_dict(p: Product, *, include_price: bool = False) -> dict:
    product = dict(
        id=p.id, name=p.name, category=p.category, texture=p.texture, targets=p.targets,
        skin_types=p.skin_types, goals=p.goals, fragrance_free=p.fragrance_free,
        ingredients=p.ingredients, description=p.description,
    )
    if include_price:
        product["price"] = p.price
    return product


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

        matched = [by_id[t] for t in p["targets"] if t in by_id]
        best = max(matched, key=lambda c: c["score"], default=None)
        target_score = best["score"] if best else 0.0
        type_match = "all" in p["skin_types"] or skin_type["id"] in p["skin_types"]
        detected = 0.7 * target_score + 0.3 * (1.0 if type_match else 0.3)
        if best and best["score"] >= 0.33:
            reasons.append(f"Cible : {best['label'].lower()}")
        if type_match and "all" not in p["skin_types"]:
            reasons.append(f"Adapté à votre type de peau ({skin_type['label'].lower()})")

        tex_ok = not texture or p["texture"] == texture
        goal_ok = not goals or any(g in goals for g in p["goals"])
        pref = (0.5 if tex_ok else 0) + (0.5 if goal_ok else 0)
        if texture and tex_ok:
            reasons.append("Texture souhaitée")
        if goals and goal_ok:
            reasons.append("Correspond à votre objectif")

        prod = 1.0 if p["category"] in need_cats else 0.4
        if gentle:
            if p["fragrance_free"]:
                reasons.append("Sans parfum")
            else:
                prod -= 0.3
        if p["category"] in need_cats:
            reasons.append("Catégorie adaptée à vos besoins")

        dist = lo - p["price"] if p["price"] < lo else (p["price"] - hi if p["price"] > hi else 0)
        budget = _clamp(1 - dist / 20) if prefs.get("budget") else 1.0
        if prefs.get("budget") and dist == 0:
            reasons.append("Dans votre budget")

        score = 0.4 * detected + 0.25 * pref + 0.2 * _clamp(prod) + 0.15 * budget
        out.append({**p, "score": round(_clamp(score), 4), "reasons": reasons})

    out.sort(key=lambda r: r["score"], reverse=True)
    keep = ("id", "name", "category", "texture", "score", "reasons", "description", "ingredients")
    return [{k: r[k] for k in keep} for r in out[:limit]]


def recommend_with_gemini(
    concerns: list[dict],
    skin_type: dict,
    prefs: dict,
    products: list[dict],
    limit: int = 6,
) -> list[dict]:
    rule_results = recommend(concerns, skin_type, prefs, products, limit=20)
    if not settings.gemini_api_key:
        return rule_results[:limit]

    try:
        from google import genai

        candidates = [
            {
                "id": product["id"],
                "name": product["name"],
                "category": product["category"],
                "texture": product["texture"],
                "ingredients": product["ingredients"],
                "targets": product.get("targets", []),
                "skin_types": product.get("skin_types", []),
                "description": product["description"],
                "rule_score": product["score"],
                "rule_reasons": product["reasons"],
            }
            for product in rule_results
        ]
        prompt = (
            "You are a cosmetic product recommender. Return only valid JSON. "
            "Rank the candidates for this user. Do not invent products or ingredients. "
            "Avoid products that match the user's avoid list or conflict with sensitivities. "
            "Output an object with key 'recommendations', containing objects with "
            "'id', 'llm_score' from 0 to 1, and 'llm_reason' in French. "
            "Use no medical diagnosis language.\n\n"
            f"Skin type: {json.dumps(skin_type, ensure_ascii=False)}\n"
            f"Concerns: {json.dumps(concerns, ensure_ascii=False)}\n"
            f"Preferences: {json.dumps(prefs, ensure_ascii=False)}\n"
            f"Candidates: {json.dumps(candidates, ensure_ascii=False)}\n"
            f"Maximum recommendations: {limit}"
        )

        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        payload = json.loads(response.text)
        ranked = payload.get("recommendations", []) if isinstance(payload, dict) else []

        by_id = {product["id"]: product for product in rule_results}
        output = []
        seen = set()
        for item in ranked:
            product_id = item.get("id")
            product = by_id.get(product_id)
            if not product or product_id in seen:
                continue
            llm_score = max(0.0, min(1.0, float(item.get("llm_score", 0))))
            reason = str(item.get("llm_reason", "")).strip()
            reasons = list(product["reasons"])
            if reason:
                reasons.insert(0, reason)
            output.append({
                **product,
                "score": round(0.7 * llm_score + 0.3 * product["score"], 4),
                "reasons": reasons,
            })
            seen.add(product_id)

        for product in rule_results:
            if product["id"] not in seen:
                output.append(product)
            if len(output) >= limit:
                break

        return sorted(output[:limit], key=lambda item: item["score"], reverse=True)
    except Exception as exc:
        log.warning("Gemini reranking unavailable; using rule-based recommendations: %s", exc)
        return rule_results[:limit]
