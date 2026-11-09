import { createContext, useContext, useEffect, useState } from "react";
import * as auth from "../services/auth";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(auth.getCurrentUser());

  const logout = () => {
    auth.logout();
    setUser(null);
  };
  const login = async (data) => setUser(await auth.login(data));
  const register = (data) => auth.register(data);

  // Après une modification du profil (nom, photo) : met à jour l'app et le cache local
  const updateUser = (updated) => {
    auth.cacheUser(updated);
    setUser(updated);
  };

  // Au chargement de la page : récupère le profil à jour (photo comprise) depuis le serveur
  useEffect(() => {
    if (!auth.getCurrentUser()) return;
    if (!auth.hasToken()) {
      logout(); // ancienne session simulée, sans vrai jeton
      return;
    }
    auth
      .fetchMe()
      .then(setUser)
      .catch((err) => {
        if (err.response?.status === 401) logout();
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <AuthContext.Provider value={{ user, login, register, logout, updateUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);