import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { SlidersHorizontal, ScanFace, Sprout, ArrowRight, CheckCircle2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import { hasSavedPrefs } from "../services/prefs";
import { levelLabel, levelClass, pct } from "../utils/format";
import Stepper from "../components/Stepper";
import Ring from "../components/Ring";

const container = { hidden: {}, show: { transition: { staggerChildren: 0.1 } } };
const item = { hidden: { opacity: 0, y: 18 }, show: { opacity: 1, y: 0 } };

export default function Home() {
  const { user } = useAuth();
  const { result, images } = useAnalysis();
  const prefsDone = hasSavedPrefs(user.email);

  const steps = [
    { label: "Préférences", done: prefsDone, to: "/preferences" },
    { label: "Photos", done: images.length >= 3 || !!result, to: "/camera" },
    { label: "Résultats", done: !!result, to: "/results" },
  ];

  const tiles = [
    { to: "/preferences", icon: SlidersHorizontal, title: "Mes préférences", text: "Objectif, texture, budget, sensibilités.", done: prefsDone },
    { to: "/camera", icon: ScanFace, title: "Analyser mon visage", text: "3 à 5 photos avec votre caméra.", done: !!result },
    { to: "/results", icon: Sprout, title: "Mes recommandations", text: "Type de peau et produits adaptés.", done: !!result },
  ];

  return (
    <motion.div variants={container} initial="hidden" animate="show">
      <motion.section variants={item} className="hero-card">
        <div>
          <span className="pill">Bienvenue</span>
          <h1>Bonjour {user.name} 👋</h1>
          <p>Complétez les 3 étapes pour obtenir une routine cosmétique adaptée à votre peau.</p>
          <Link to={prefsDone ? "/camera" : "/preferences"} className="btn light">
            {prefsDone ? "Lancer l'analyse" : "Commencer"} <ArrowRight size={18} />
          </Link>
        </div>
        <div className="hero-art" aria-hidden="true"><ScanFace size={96} strokeWidth={1.2} /></div>
      </motion.section>

      <motion.div variants={item}><Stepper steps={steps} /></motion.div>

      <div className="grid">
        {tiles.map(({ to, icon: Icon, title, text, done }) => (
          <motion.div key={to} variants={item} whileHover={{ y: -6 }}>
            <Link to={to} className="card tile">
              <span className="tile-icon"><Icon size={24} /></span>
              <h3>{title}</h3>
              <p>{text}</p>
              {done && <span className="badge ok"><CheckCircle2 size={14} /> Terminé</span>}
            </Link>
          </motion.div>
        ))}
      </div>

      {result && (
        <motion.section variants={item} className="card last-analysis">
          <Ring value={result.skinType.confidence ?? 0.8} size={92} />
          <div>
            <h3>Dernière analyse</h3>
            <p>Type de peau estimé : <strong>{result.skinType.label}</strong></p>
            <div className="mini-tags">
              {result.concerns.slice(0, 3).map((c) => (
                <span key={c.id} className={`tag ${levelClass(c.score)}`}>{c.label} · {levelLabel(c.score)} ({pct(c.score)}%)</span>
              ))}
            </div>
            <Link to="/results" className="btn-link">Voir le détail <ArrowRight size={16} /></Link>
          </div>
        </motion.section>
      )}
    </motion.div>
  );
}
