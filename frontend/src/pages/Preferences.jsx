import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import { Check, ArrowRight } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import Chips from "../components/Chips";
import { loadPrefs, savePrefs, fetchPrefs } from "../services/prefs";
import { GOALS, TEXTURES, BUDGETS, SENSITIVITIES, AGES, SUN } from "../services/options";

// level : richesse de la texture (1 = très légère, 3 = riche)
const TEXTURE_INFO = {
  gel: { text: "Frais et léger", level: 2 },
  creme: { text: "Riche et nourrissante", level: 3 },
  fluide: { text: "Très fine, absorption rapide", level: 1 },
};
const LEVEL_LABEL = { 1: "Très légère", 2: "Intermédiaire", 3: "Riche" };

const labelOf = (list, id) => list.find((x) => x.id === id)?.label ?? id;
const labelsOf = (list, ids = []) => ids.map((id) => labelOf(list, id));

function Section({ title, hint, status, done, delay = 0, children }) {
  return (
    <motion.section className="pref-section" initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay }}>
      <header className="pref-head">
        <div>
          <h3>{title}</h3>
          <p>{hint}</p>
        </div>
        <span className={`pref-status${done ? " done" : ""}`}>{status}</span>
      </header>
      <div className="pref-body">{children}</div>
    </motion.section>
  );
}

export default function Preferences() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [prefs, setPrefs] = useState(loadPrefs(user.email)); // cache, affiché tout de suite
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");
  const touched = useRef(false);

  // Charge les préférences enregistrées en base (source de vérité)
  useEffect(() => {
    let alive = true;
    fetchPrefs(user.email).then((p) => {
      if (alive && !touched.current) setPrefs(p);
    });
    return () => {
      alive = false;
    };
  }, [user.email]);

  const set = (key) => (value) => {
    touched.current = true;
    setPrefs((p) => ({ ...p, [key]: value }));
    setSaved(false);
  };

  const handleSave = async (e) => {
    e.preventDefault();
    setError("");
    try {
      await savePrefs(user.email, prefs);
      setSaved(true);
    } catch {
      setError("Enregistrement impossible : serveur injoignable ou session expirée.");
    }
  };

  // --- Résumé dynamique ---
  const goals = prefs.goals || [];
  const sensitivities = prefs.sensitivities || [];
  const other = (prefs.other || "").trim();
  const avoid = (prefs.avoid || "").trim();

  const goalsText = [...labelsOf(GOALS, goals), ...(other ? [other] : [])].join(", ");
  const sensText = [...labelsOf(SENSITIVITIES, sensitivities), ...(avoid ? [`éviter : ${avoid}`] : [])].join(", ");
  const rows = [
    ["Objectifs", goalsText],
    ["Texture", prefs.texture ? labelOf(TEXTURES, prefs.texture) : ""],
    ["Budget", prefs.budget ? labelOf(BUDGETS, prefs.budget) : ""],
    ["Sensibilités", sensText],
    ["Tranche d'âge", prefs.age || ""],
    ["Soleil", prefs.sun ? labelOf(SUN, prefs.sun) : ""],
  ];
  const filled = [goalsText, prefs.texture, prefs.budget, prefs.age, prefs.sun].filter(Boolean).length;
  const TOTAL = 5;

  return (
    <form onSubmit={handleSave}>
      <span className="step-tag">Étape 1 sur 3</span>
      <h1 className="page-title">Mes préférences</h1>
      <p className="muted">Ces choix complètent l'analyse de vos photos pour affiner les recommandations.</p>

      <div className="pref-layout">
        <div className="pref-main">
          <Section title="Objectif" hint="Ce que vous souhaitez améliorer en priorité." delay={0.04}
            done={goals.length > 0} status={goals.length ? `${goals.length} sélectionné${goals.length > 1 ? "s" : ""}` : "Conseillé"}>
            <Chips multiple options={GOALS} value={prefs.goals} onChange={set("goals")} />
            <div className="field plain">
              <input aria-label="Autre objectif" placeholder="Autre objectif (optionnel)" value={prefs.other || ""} onChange={(e) => set("other")(e.target.value)} />
            </div>
          </Section>

          <Section title="Texture préférée" hint="La jauge indique la richesse de la texture, de très légère à riche." delay={0.08}
            done={!!prefs.texture} status={prefs.texture ? labelOf(TEXTURES, prefs.texture) : "Optionnel"}>
            <div className="opt-grid" role="radiogroup" aria-label="Texture préférée">
              {TEXTURES.map((t) => {
                const info = TEXTURE_INFO[t.id] || {};
                const active = prefs.texture === t.id;
                return (
                  <button type="button" key={t.id} role="radio" aria-checked={active} className={`opt${active ? " active" : ""}`}
                    onClick={() => set("texture")(active ? "" : t.id)}>
                    <span className="opt-top">
                      <span className="opt-radio" aria-hidden="true">{active && <Check size={12} strokeWidth={3} />}</span>
                      <strong>{t.label}</strong>
                    </span>
                    <small>{info.text}</small>
                    <span className="meter">
                      {[1, 2, 3].map((n) => <i key={n} className={n <= (info.level || 0) ? "on" : ""} />)}
                      <em>{LEVEL_LABEL[info.level]}</em>
                    </span>
                  </button>
                );
              })}
            </div>
          </Section>

          <Section title="Budget par produit" hint="Pour ne vous proposer que des produits dans votre gamme de prix." delay={0.12}
            done={!!prefs.budget} status={prefs.budget ? labelOf(BUDGETS, prefs.budget) : "Optionnel"}>
            <div className="segmented wide" role="radiogroup" aria-label="Budget par produit">
              {BUDGETS.map((b) => (
                <button type="button" key={b.id} role="radio" aria-checked={prefs.budget === b.id} className={prefs.budget === b.id ? "on" : ""}
                  onClick={() => set("budget")(prefs.budget === b.id ? "" : b.id)}>{b.label}</button>
              ))}
            </div>
          </Section>

          <Section title="Sensibilités" hint="Réactions connues de votre peau et ingrédients à écarter." delay={0.16}
            done={sensitivities.length > 0 || !!avoid} status={sensitivities.length || avoid ? "Renseigné" : "Optionnel"}>
            <Chips multiple options={SENSITIVITIES} value={prefs.sensitivities} onChange={set("sensitivities")} />
            <div className="field plain">
              <input aria-label="Ingrédients à éviter" placeholder="Ingrédients à éviter, séparés par des virgules (ex. parfum, alcool)"
                value={prefs.avoid || ""} onChange={(e) => set("avoid")(e.target.value)} />
            </div>
          </Section>

          <Section title="Profil" hint="Deux informations qui influencent les besoins de votre peau." delay={0.2}
            done={!!prefs.age && !!prefs.sun} status={prefs.age && prefs.sun ? "Complet" : "Conseillé"}>
            <div className="pref-split">
              <div>
                <label>Tranche d'âge</label>
                <Chips options={AGES.map((a) => ({ id: a, label: a }))} value={prefs.age} onChange={set("age")} />
              </div>
              <div>
                <label>Exposition au soleil</label>
                <Chips options={SUN} value={prefs.sun} onChange={set("sun")} />
              </div>
            </div>
          </Section>
        </div>

        <aside className="pref-aside" aria-label="Résumé de vos préférences">
          <div className="pref-summary">
            <h3>Votre profil cosmétique</h3>
            <div className="pref-progress">
              <div className="pref-bar"><span style={{ width: `${(filled / TOTAL) * 100}%` }} /></div>
              <span>{filled}/{TOTAL}</span>
            </div>

            <dl>
              {rows.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd className={v ? "" : "empty"}>{v || "Non renseigné"}</dd>
                </div>
              ))}
            </dl>

            <div className="pref-actions">
              <AnimatePresence>
                {saved && (
                  <motion.span className="ok-text" initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                    <Check size={16} /> Préférences enregistrées
                  </motion.span>
                )}
              </AnimatePresence>
              {error && <span className="error">{error}</span>}
              <button className="btn" type="submit">Enregistrer</button>
              {saved && (
                <button type="button" className="btn-ghost" onClick={() => navigate("/camera")}>
                  Passer à l'analyse <ArrowRight size={16} />
                </button>
              )}
            </div>
          </div>
        </aside>
      </div>
    </form>
  );
}