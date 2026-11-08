import { NavLink, useNavigate } from "react-router-dom";
import { Home, ScanFace, SlidersHorizontal, LogOut, Sparkles, Sprout } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";

export default function Navbar() {
  const { user, logout } = useAuth();
  const { reset } = useAnalysis();
  const navigate = useNavigate();

  const handleLogout = () => {
    reset();
    logout();
    navigate("/login");
  };

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <div className="brand"><span className="brand-icon"><Sparkles size={18} /></span>SkinSense <b>AI</b></div>
        <nav>
          <NavLink to="/" end><Home size={18} /><span>Accueil</span></NavLink>
          <NavLink to="/preferences"><SlidersHorizontal size={18} /><span>Préférences</span></NavLink>
          <NavLink to="/camera"><ScanFace size={18} /><span>Analyse</span></NavLink>
          <NavLink to="/results"><Sprout size={18} /><span>Résultats</span></NavLink>
        </nav>
        <div className="nav-user">
          <span className="avatar">{user.name?.[0]?.toUpperCase() || "U"}</span>
          <span className="nav-name">{user.name}</span>
          <button className="icon-btn" onClick={handleLogout} title="Déconnexion"><LogOut size={18} /></button>
        </div>
      </div>
    </header>
  );
}
