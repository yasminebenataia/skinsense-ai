// Authentification SIMULÉE (localStorage). À remplacer par des appels
// api.post("/api/auth/login") / "/api/auth/register" quand le backend sera prêt.
const USERS_KEY = "skinsense_users";
const getUsers = () => JSON.parse(localStorage.getItem(USERS_KEY) || "[]");

export async function login({ email, password }) {
  const u = getUsers().find((u) => u.email === email && u.password === password);
  if (!u) throw new Error("Email ou mot de passe incorrect");
  const user = { name: u.name, email: u.email };
  localStorage.setItem("token", "mock-token");
  localStorage.setItem("user", JSON.stringify(user));
  return user;
}

export async function register({ name, email, password }) {
  const users = getUsers();
  if (users.some((u) => u.email === email)) throw new Error("Email déjà utilisé");
  users.push({ name, email, password });
  localStorage.setItem(USERS_KEY, JSON.stringify(users));
  return login({ email, password });
}

export function logout() {
  localStorage.removeItem("token");
  localStorage.removeItem("user");
}

export const getCurrentUser = () => JSON.parse(localStorage.getItem("user") || "null");
