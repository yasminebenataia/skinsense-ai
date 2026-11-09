import api from "./api";

// Le token est stocké sous "access_token" : c'est la clé lue par l'intercepteur de api.js.
function save({ token, user }) {
  localStorage.setItem("access_token", token);
  cacheUser(user);
  return user;
}

function message(err) {
  const detail = err.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return "Données invalides : vérifiez le formulaire.";
  if (!err.response) return "Serveur injoignable. Le backend est-il lancé ?";
  return "Une erreur est survenue. Réessayez.";
}

export async function login({ email, password }) {
  try {
    const { data } = await api.post("/api/auth/login", { email, password });
    return save(data);
  } catch (err) {
    throw new Error(message(err));
  }
}

export async function register({ name, email, password }) {
  try {
    await api.post("/api/auth/register", { name, email, password });
  } catch (err) {
    throw new Error(message(err));
  }
}

export function logout() {
  localStorage.removeItem("access_token");
  localStorage.removeItem("user");
  localStorage.removeItem("token"); // ancien jeton de la version simulée
}

export const getCurrentUser = () => JSON.parse(localStorage.getItem("user") || "null");
export const hasToken = () => Boolean(localStorage.getItem("access_token"));
export const cacheUser = (user) => localStorage.setItem("user", JSON.stringify(user));

// Récupère le profil à jour depuis le serveur (nom, photo...)
export async function fetchMe() {
  const { data } = await api.get("/api/profile");
  cacheUser(data);
  return data;
}