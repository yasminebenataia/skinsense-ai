import { useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { Sparkles, Mail, Lock, User, Eye, EyeOff, ShieldCheck, Loader2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";

const STEPS = [
  { title: "Indiquez vos préférences", text: "Objectif, texture, budget et sensibilités." },
  { title: "Prenez quelques photos", text: "De 1 à 5 clichés, de face et de profil." },
  { title: "Recevez votre routine", text: "Type de peau, caractéristiques visibles et produits expliqués." },
];

function Input({ id, label, icon: Icon, hint, children }) {
  return (
    <div className="form-group">
      <label htmlFor={id}>{label}</label>
      <div className="field">
        <Icon size={18} />
        {children}
      </div>
      {hint && <p className="form-hint">{hint}</p>}
    </div>
  );
}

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
      <motion.section className="auth-hero" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.6 }}>
        <div className="brand">
          <span className="brand-icon"><Sparkles size={16} /></span>
          <span>SkinSense <b>AI</b></span>
        </div>

        <div className="auth-hero-body">
          <h1>Comprendre votre peau, <span className="grad">simplement.</span></h1>
          <p className="hero-sub">
            Quelques photos et vos préférences suffisent pour obtenir une analyse claire et une routine cosmétique adaptée.
          </p>
          <ol className="auth-steps">
            {STEPS.map(({ title, text }, i) => (
              <li key={title}>
                <span className="num">{i + 1}</span>
                <div><strong>{title}</strong><span>{text}</span></div>
              </li>
            ))}
          </ol>
        </div>

        <p className="auth-note">
        
         
        </p>
      </motion.section>

      <motion.section className="auth-panel" initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.1 }}>
        <div className="card auth-card">
          <div className="segmented" role="tablist">
            <button type="button" role="tab" aria-selected={!isRegister} className={!isRegister ? "on" : ""} onClick={() => switchTab(false)}>Connexion</button>
            <button type="button" role="tab" aria-selected={isRegister} className={isRegister ? "on" : ""} onClick={() => switchTab(true)}>Inscription</button>
          </div>

          <h2>{isRegister ? "Créer votre compte" : "Content de vous revoir"}</h2>
          <p className="auth-sub">
            {isRegister ? "Quelques secondes suffisent pour commencer." : "Connectez-vous pour reprendre votre analyse."}
          </p>

          {success && <p className="success" role="status">{success}</p>}

          <form onSubmit={handleSubmit} noValidate={false}>
            {isRegister && (
              <Input id="auth-name" label="Nom" icon={User}>
                <input id="auth-name" name="name" placeholder="Votre prénom ou nom" autoComplete="name"
                  value={form.name} onChange={handleChange} required />
              </Input>
            )}
            <Input id="auth-email" label="Adresse e-mail" icon={Mail}>
              <input id="auth-email" name="email" type="email" placeholder="vous@exemple.com" autoComplete="email"
                value={form.email} onChange={handleChange} required />
            </Input>
            <Input id="auth-password" label="Mot de passe" icon={Lock} hint={isRegister ? "6 caractères minimum." : undefined}>
              <input id="auth-password" name="password" type={showPwd ? "text" : "password"} placeholder="••••••••"
                autoComplete={isRegister ? "new-password" : "current-password"}
                value={form.password} onChange={handleChange} required minLength={6} />
              <button type="button" className="eye" onClick={() => setShowPwd(!showPwd)}
                aria-label={showPwd ? "Masquer le mot de passe" : "Afficher le mot de passe"}>
                {showPwd ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </Input>

            {error && <p className="error" role="alert">{error}</p>}

            <button className="btn big" type="submit" disabled={loading}>
              {loading ? <Loader2 className="spin" size={18} /> : isRegister ? "Créer mon compte" : "Se connecter"}
            </button>
          </form>

          <p className="auth-switch">
            {isRegister ? "Déjà inscrit ? " : "Pas encore de compte ? "}
            <button type="button" onClick={() => switchTab(!isRegister)}>
              {isRegister ? "Se connecter" : "Créer un compte"}
            </button>
          </p>
        </div>
      </motion.section>
    </div>
  );
}