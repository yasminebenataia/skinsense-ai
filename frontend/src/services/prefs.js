import api from "./api";

// Le mock n'est actif que si VITE_USE_MOCK=true
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

export const DEFAULT_PREFS = {
  goals: [],
  other: "",
  texture: "",
  budget: "",
  sensitivities: [],
  avoid: "",
  age: "",
  sun: "",
};

// localStorage = simple CACHE d'affichage. La source de vérité est la base (table user_preferences).
const key = (email) => `skinsense_prefs_${email}`;
const isEmpty = (p) => !Object.values(p).some((v) => (Array.isArray(v) ? v.length : v));

export const hasSavedPrefs = (email) => !!localStorage.getItem(key(email));
export const loadPrefs = (email) => ({
  ...DEFAULT_PREFS,
  ...JSON.parse(localStorage.getItem(key(email)) || "{}"),
});

// Lit les préférences depuis le serveur et met à jour le cache
export async function fetchPrefs(email) {
  if (USE_MOCK) return loadPrefs(email);
  try {
    const { data } = await api.get("/api/preferences");
    const prefs = { ...DEFAULT_PREFS, ...data };
    if (isEmpty(prefs)) localStorage.removeItem(key(email));
    else localStorage.setItem(key(email), JSON.stringify(prefs));
    return prefs;
  } catch {
    return loadPrefs(email); // serveur injoignable : on garde le cache
  }
}

// Enregistre en base (lève une erreur si le serveur refuse) puis met à jour le cache
export async function savePrefs(email, prefs) {
  if (!USE_MOCK) await api.put("/api/preferences", prefs);
  localStorage.setItem(key(email), JSON.stringify(prefs));
  return prefs;
}