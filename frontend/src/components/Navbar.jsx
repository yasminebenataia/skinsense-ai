import { useEffect, useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { Home, ScanFace, SlidersHorizontal, LogOut, Sparkles, Sprout } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import Avatar from "./Avatar";

const links = [
  { to: "/", label: "Accueil", icon: Home, end: true },
  { to: "/preferences", label: "Préférences", icon: SlidersHorizontal },
  { to: "/camera", label: "Analyse", icon: ScanFace },
  { to: "/results", label: "Résultats", icon: Sprout },
];

export default function Navbar() {
  const { user, logout } = useAuth();
  const { reset } = useAnalysis();
  const navigate = useNavigate();
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const handleLogout = () => {
    reset();
    logout();
    navigate("/login");
  };

  return (
    <header className={`navbar${scrolled ? " scrolled" : ""}`}>
      <div className="navbar-inner">
        <Link to="/" className="brand">
          <motion.span
            className="brand-icon"
            whileHover={{ rotate: 15, scale: 1.1 }}
            transition={{ type: "spring", stiffness: 300 }}
          >
            <Sparkles size={16} />
          </motion.span>
          <span>SkinSense <b>AI</b></span>
        </Link>

        <nav>
          {links.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className="nav-link">
              {({ isActive }) => (
                <>
                  <motion.span
                    className="nav-ico"
                    whileHover={{ rotate: -10, scale: 1.18 }}
                    whileTap={{ scale: 0.9 }}
                  >
                    <Icon size={18} />
                  </motion.span>
                  <span className="nav-label">{label}</span>
                  {isActive && (
                    <motion.span
                      layoutId="nav-dot"
                      className="nav-dot"
                      transition={{ type: "spring", stiffness: 380, damping: 30 }}
                    />
                  )}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <div className="nav-user">
          <Link to="/profile" className="nav-profile" title="Mon profil">
            <Avatar user={user} />
            <span className="nav-name">{user.name}</span>
          </Link>
          <motion.button
            className="icon-btn"
            onClick={handleLogout}
            title="Déconnexion"
            whileHover={{ scale: 1.1 }}
            whileTap={{ scale: 0.9 }}
          >
            <LogOut size={18} />
          </motion.button>
        </div>
      </div>
    </header>
  );
}