import { CATALOG } from "./catalog";

const BUDGET_RANGES = { low: [0, 20], mid: [20, 40], high: [40, Infinity] };
const clamp = (x) => Math.max(0, Math.min(1, x));

// Transforme les caractéristiques visibles en besoins cosmétiques (pas de diagnostic médical)
export function deriveNeeds(concerns) {
  const s = (id) => concerns.find((c) => c.id === id)?.score ?? 0;
  const needs = ["hydratation", "protection solaire"];
  if (s("imperfections") >= 0.33 || s("texture") >= 0.5) needs.unshift("nettoyage doux");
  if (s("imperfections") >= 0.33) needs.push("soin ciblant les imperfections");
  if (s("rougeurs") >= 0.33) needs.push("apaisement des rougeurs");
  if (s("pigmentation") >= 0.33) needs.push("uniformisation du teint");
  return needs;
}

const needToCategory = (need) =>
  need === "nettoyage doux" ? "Nettoyant"
  : need === "hydratation" ? "Hydratant"
  : need === "protection solaire" ? "Protection solaire"
  : "Sérum";

// Score = 40 % caractéristiques détectées + 25 % préférences + 20 % produit + 15 % budget
export function recommend({ concerns, skinType }, prefs, limit = 6) {
  const avoid = (prefs.avoid || "").split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
  const needs = deriveNeeds(concerns);
  const needCats = new Set(needs.map(needToCategory));
  const [min, max] = BUDGET_RANGES[prefs.budget] || [0, Infinity];
  const gentle = prefs.sensitivities.includes("sensible") || prefs.sensitivities.includes("sans_parfum");

  return CATALOG
    .filter((p) => !avoid.some((a) => p.ingredients.some((i) => i.toLowerCase().includes(a))))
    .map((p) => {
      const reasons = [];

      // 40 % : caractéristiques détectées
      const matched = p.targets.map((t) => concerns.find((c) => c.id === t));
      const best = matched.filter(Boolean).sort((a, b) => b.score - a.score)[0];
      const targetScore = best ? best.score : 0;
      const typeMatch = p.skinTypes.includes("all") || p.skinTypes.includes(skinType.id);
      const detected = 0.7 * targetScore + 0.3 * (typeMatch ? 1 : 0.3);
      if (best && best.score >= 0.33) reasons.push(`Cible : ${best.label.toLowerCase()}`);
      if (typeMatch && !p.skinTypes.includes("all")) reasons.push(`Adapté à votre type de peau (${skinType.label.toLowerCase()})`);

      // 25 % : préférences utilisateur
      const texOk = !prefs.texture || p.texture === prefs.texture;
      const goalOk = prefs.goals.length === 0 || p.goals.some((g) => prefs.goals.includes(g));
      const pref = (texOk ? 0.5 : 0) + (goalOk ? 0.5 : 0);
      if (prefs.texture && texOk) reasons.push("Texture souhaitée");
      if (prefs.goals.length && goalOk) reasons.push("Correspond à votre objectif");

      // 20 % : caractéristiques du produit
      let prod = needCats.has(p.category) ? 1 : 0.4;
      if (gentle) {
        if (p.fragranceFree) reasons.push("Sans parfum");
        else prod -= 0.3;
      }
      if (needCats.has(p.category)) reasons.push("Catégorie adaptée à vos besoins");

      // 15 % : budget
      const dist = p.price < min ? min - p.price : p.price > max ? p.price - max : 0;
      const budget = prefs.budget ? clamp(1 - dist / 20) : 1;
      if (prefs.budget && dist === 0) reasons.push("Dans votre budget");

      const score = 0.4 * detected + 0.25 * pref + 0.2 * clamp(prod) + 0.15 * budget;
      return { ...p, score: clamp(score), reasons };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

// Analyse SIMULÉE (remplacée par le CNN du backend)
export function mockAnalysis(prefs) {
  const j = () => (Math.random() - 0.5) * 0.1;
  const concerns = [
    { id: "imperfections", label: "Imperfections", score: clamp(0.78 + j()) },
    { id: "texture", label: "Texture irrégulière", score: clamp(0.65 + j()) },
    { id: "rougeurs", label: "Rougeurs", score: clamp(0.5 + j()) },
    { id: "pigmentation", label: "Pigmentation", score: clamp(0.3 + j()) },
    { id: "secheresse", label: "Sécheresse", score: clamp(0.25 + j()) },
  ];
  const skinType = { id: "oily", label: "Grasse", confidence: clamp(0.84 + j()) };
  return {
    skinType,
    concerns,
    needs: deriveNeeds(concerns),
    recommendations: recommend({ concerns, skinType }, prefs),
    simulated: true,
  };
}
