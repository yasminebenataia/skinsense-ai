import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import { Target, Droplets, Wallet, ShieldAlert, UserRound, Save, ArrowRight, CheckCircle2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import Chips from "../components/Chips";
import { loadPrefs, savePrefs } from "../services/prefs";
import { GOALS, TEXTURES, BUDGETS, SENSITIVITIES, AGES, SUN } from "../services/options";

const TEXTURE_INFO = {
  gel: { emoji: "💧", text: "Frais et léger" },
  creme: { emoji: "🧴", text: "Riche et nourrissante" },
  fluide: { emoji: "🌫️", text: "Très fine, absorption rapide" },
};

function Section({ icon: Icon, title, children, delay = 0 }) {
  return (
    <motion.section className="card" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay }}>
      <h3 className="section-title"><span className="title-icon"><Icon size={18} /></span>{title}</h3>
      {children}
    </motion.section>
  );
}

export default function Preferences() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [prefs, setPrefs] = useState(loadPrefs(user.email));
  const [saved, setSaved] = useState(false);

  const set = (key) => (value) => {
    setPrefs((p) => ({ ...p, [key]: value }));
    setSaved(false);
  };

  const handleSave = (e) => {
    e.preventDefault();
    savePrefs(user.email, prefs);
    setSaved(true);
  };

  return (
    <form onSubmit={handleSave}>
      <h1 className="page-title">Mes préférences</h1>
      <p className="muted">Ces choix complètent l'analyse de vos photos pour affiner les recommandations.</p>

      <Section icon={Target} title="Objectif" delay={0.05}>
        <Chips multiple options={GOALS} value={prefs.goals} onChange={set("goals")} />
        <div className="field plain"><input placeholder="Autre objectif (optionnel)" value={prefs.other} onChange={(e) => set("other")(e.target.value)} /></div>
      </Section>

      <Section icon={Droplets} title="Texture préférée" delay={0.1}>
        <div className="option-cards">
          {TEXTURES.map((t) => (
            <button type="button" key={t.id} className={`option-card ${prefs.texture === t.id ? "active" : ""}`}
              onClick={() => set("texture")(prefs.texture === t.id ? "" : t.id)}>
              <span className="emoji">{TEXTURE_INFO[t.id].emoji}</span>
              <strong>{t.label}</strong>
              <small>{TEXTURE_INFO[t.id].text}</small>
            </button>
          ))}
        </div>
      </Section>

      <Section icon={Wallet} title="Budget par produit" delay={0.15}>
        <div className="segmented wide">
          {BUDGETS.map((b) => (
            <button type="button" key={b.id} className={prefs.budget === b.id ? "on" : ""}
              onClick={() => set("budget")(prefs.budget === b.id ? "" : b.id)}>{b.label}</button>
          ))}
        </div>
      </Section>

      <Section icon={ShieldAlert} title="Sensibilités" delay={0.2}>
        <Chips multiple options={SENSITIVITIES} value={prefs.sensitivities} onChange={set("sensitivities")} />
        <div className="field plain"><input placeholder="Ingrédients à éviter, séparés par des virgules (ex. parfum, alcool)"
          value={prefs.avoid} onChange={(e) => set("avoid")(e.target.value)} /></div>
      </Section>

      <Section icon={UserRound} title="Profil" delay={0.25}>
        <label>Tranche d'âge</label>
        <Chips options={AGES.map((a) => ({ id: a, label: a }))} value={prefs.age} onChange={set("age")} />
        <label>Exposition au soleil</label>
        <Chips options={SUN} value={prefs.sun} onChange={set("sun")} />
      </Section>

      <div className="savebar">
        <AnimatePresence>
          {saved && (
            <motion.span className="ok-text" initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }}>
              <CheckCircle2 size={18} /> Préférences enregistrées
            </motion.span>
          )}
        </AnimatePresence>
        <div className="spacer" />
        {saved && <button type="button" className="btn-ghost" onClick={() => navigate("/camera")}>Passer à l'analyse <ArrowRight size={16} /></button>}
        <button className="btn" type="submit"><Save size={18} /> Enregistrer</button>
      </div>
    </form>
  );
}
