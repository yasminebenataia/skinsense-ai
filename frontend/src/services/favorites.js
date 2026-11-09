const key = (email) => `skinsense_fav_${email}`;
export const loadFavorites = (email) => JSON.parse(localStorage.getItem(key(email)) || "[]");
export function toggleFavorite(email, id) {
  const favs = loadFavorites(email);
  const next = favs.includes(id) ? favs.filter((f) => f !== id) : [...favs, id];
  localStorage.setItem(key(email), JSON.stringify(next));
  return next;
}
