import { useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { Sparkles, Mail, Lock, User, Eye, EyeOff, ScanFace, SlidersHorizontal, ShoppingBag, Loader2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";

const FEATURES = [
  { icon: ScanFace, title: "Analyse par IA", text: "Type de peau et caractéristiques visibles à partir de vos photos." },
  { icon: SlidersHorizontal, title: "Vos préférences", text: "Texture, budget et sensibilités pris en compte." },
  { icon: ShoppingBag, title: "Produits ciblés", text: "Une sélection personnalisée avec explication." },
];

export default function Auth() {
  const [isRegister, setIsRegister] = useState(false);
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [showPwd, setShowPwd] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [loading, setLoading] = useState(false);
  const { user, login, register } = useAuth();
  const navigate = useNavigate();

  if (user) return <Navigate to="/" replace />;

  const handleChange = (e) => setForm({ ...form, [e.target.name]: e.target.value });

  const switchTab = (toRegister) => {
    setIsRegister(toRegister);
    setError("");
    setSuccess("");
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    setLoading(true);
    try {
      if (isRegister) {
        // Inscription : on ne connecte PAS l'utilisateur, on le renvoie vers l'onglet Connexion
        await register(form);
        setIsRegister(false);
        setForm({ name: "", email: form.email, password: "" });
        setSuccess("Compte créé avec succès. Connectez-vous pour continuer.");
      } else {
        await login(form);
        navigate("/");
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="bg-blobs" aria-hidden="true"><i /><i /><i /></div>

      <motion.section className="auth-hero" initial={{ opacity: 0, x: -30 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.6 }}>
        <div className="brand light"><span className="brand-icon"><Sparkles size={18} /></span>SkinSense <b>AI</b></div>
        <h1>Votre peau, <span className="grad">analysée par l'IA</span></h1>
        <p className="hero-sub">Prenez quelques photos, indiquez vos préférences et recevez une routine cosmétique personnalisée.</p>
        <ul className="features">
          {FEATURES.map(({ icon: Icon, title, text }, i) => (
            <motion.li key={title} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 + i * 0.15 }}>
              <span className="feat-icon"><Icon size={20} /></span>
              <div><strong>{title}</strong><span>{text}</span></div>
            </motion.li>
          ))}
        </ul>
      </motion.section>

      <motion.section className="auth-panel" initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.1 }}>
        <div className="card auth-card">
          <div className="segmented">
            <button type="button" className={!isRegister ? "on" : ""} onClick={() => switchTab(false)}>Connexion</button>
            <button type="button" className={isRegister ? "on" : ""} onClick={() => switchTab(true)}>Inscription</button>
          </div>
          <h2>{isRegister ? "Créer votre compte" : "Content de vous revoir"}</h2>
          {success && (
            <motion.p className="success" role="status" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
              {success}
            </motion.p>
          )}
          <form onSubmit={handleSubmit}>
            {isRegister && (
              <div className="field"><User size={18} />
                <input name="name" placeholder="Nom" value={form.name} onChange={handleChange} required />
              </div>
            )}
            <div className="field"><Mail size={18} />
              <input name="email" type="email" placeholder="Email" value={form.email} onChange={handleChange} required />
            </div>
            <div className="field"><Lock size={18} />
              <input name="password" type={showPwd ? "text" : "password"} placeholder="Mot de passe (6 caractères min.)"
                value={form.password} onChange={handleChange} required minLength={6} />
              <button type="button" className="eye" onClick={() => setShowPwd(!showPwd)} aria-label="Afficher le mot de passe">
                {showPwd ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
            {error && <motion.p className="error" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>{error}</motion.p>}
            <button className="btn big" type="submit" disabled={loading}>
              {loading ? <Loader2 className="spin" size={18} /> : isRegister ? "Créer mon compte" : "Se connecter"}
            </button>
          </form>
        </div>
      </motion.section>
    </div>
  );
}