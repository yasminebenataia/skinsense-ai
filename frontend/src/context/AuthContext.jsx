import { createContext, useCallback, useContext, useEffect, useState } from "react";
import * as auth from "../services/auth";
import api from "../services/api";

const AuthContext = createContext(null);

// Le mock n'est actif que si VITE_USE_MOCK=true
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

export function AuthProvider({ children }) {
  const [user, setUser] = useState(auth.getCurrentUser());

  const login = async (data) => setUser(await auth.login(data));
  const register = async (data) => setUser(await auth.register(data));
  const logout = () => {
    auth.logout();
    setUser(null);
  };

  // Met à jour l'utilisateur (nom, bio, avatarUrl...) avec la réponse du backend,
  // dans l'état React ET dans le localStorage (pour survivre au rechargement).
  const updateUser = useCallback((patch) => {
    const data = patch?.user ?? patch;
    if (!data) return;
    setUser((prev) => {
      if (!prev) return prev; // déconnecté : on ne recrée pas l'utilisateur
      const next = { ...prev, ...data };
      localStorage.setItem("user", JSON.stringify(next));
      return next;
    });
  }, []);

  // À la connexion / au rechargement : resynchronise le profil avec le serveur (bio, avatar...)
  useEffect(() => {
    if (USE_MOCK || !user?.email || !localStorage.getItem("token")) return;
    let alive = true;
    (async () => {
      for (const path of ["/api/profile", "/api/auth/me"]) {
        try {
          const { data } = await api.get(path);
          if (alive && data) updateUser(data);
          return;
        } catch {
          /* route absente ou erreur : on essaie la suivante */
        }
      }
    })();
    return () => {
      alive = false;
    };
  }, [user?.email, updateUser]);

  return (
    <AuthContext.Provider value={{ user, login, register, logout, updateUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);