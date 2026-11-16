import api from "./api";

const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

// localStorage = simple CACHE. La source de vérité est la base (table favorites).
const key = (email) => `skinsense_fav_${email}`;
const readCache = (email) => JSON.parse(localStorage.getItem(key(email)) || "[]");
const writeCache = (email, favs) => localStorage.setItem(key(email), JSON.stringify(favs));

export const loadFavorites = readCache;

export async function fetchFavorites(email) {
  if (USE_MOCK) return readCache(email);
  try {
    const { data } = await api.get("/api/favorites");
    writeCache(email, data);
    return data;
  } catch {
    return readCache(email);
  }
}

// Ajoute/retire un favori ; renvoie la liste à jour
export async function toggleFavorite(email, id) {
  if (USE_MOCK) {
    const favs = readCache(email);
    const next = favs.includes(id) ? favs.filter((f) => f !== id) : [...favs, id];
    writeCache(email, next);
    return next;
  }
  const { data } = await api.post(`/api/favorites/${id}`);
  writeCache(email, data);
  return data;
}