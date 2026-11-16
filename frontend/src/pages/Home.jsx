import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { SlidersHorizontal, ScanFace, Sprout, ArrowRight, CheckCircle2, Sparkles } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import { hasSavedPrefs } from "../services/prefs";
import { levelLabel, levelClass, pct } from "../utils/format";
import Ring from "../components/Ring";

const container = { hidden: {}, show: { transition: { staggerChildren: 0.1 } } };
const item = { hidden: { opacity: 0, y: 18 }, show: { opacity: 1, y: 0 } };

export default function Home() {
  const { user } = useAuth();
  const { result } = useAnalysis();
  const prefsDone = hasSavedPrefs(user.email);

  const steps = [
    { to: "/preferences", icon: SlidersHorizontal, title: "Mes préférences", text: "Objectif, texture, budget, sensibilités.", done: prefsDone },
    { to: "/camera", icon: ScanFace, title: "Analyser mon visage", text: "1 à 5 photos avec votre caméra.", done: !!result },
    { to: "/results", icon: Sprout, title: "Mes recommandations", text: "Type de peau et produits adaptés.", done: !!result },
  ];
  const doneCount = steps.filter((s) => s.done).length;
  const currentIndex = steps.findIndex((s) => !s.done);

  return (
    <motion.div className="home" variants={container} initial="hidden" animate="show">
      <section className="home-top">
        <motion.div className="home-copy" variants={item}>
          <span className="eyebrow"><Sparkles size={14} /> Analyse de peau par IA</span>
          <h1>Bonjour {user.name}</h1>
          <p>Complétez les 3 étapes pour obtenir une routine cosmétique adaptée à votre peau.</p>
          <div className="hero-actions">
            <Link to={prefsDone ? "/camera" : "/preferences"} className="btn">
              {prefsDone ? "Lancer l'analyse" : "Commencer"} <ArrowRight size={18} />
            </Link>
            <span className="hero-progress">
              <span className="dots" aria-hidden="true">
                {steps.map((s) => <i key={s.title} className={s.done ? "on" : ""} />)}
              </span>
              {doneCount}/{steps.length} étapes
            </span>
          </div>
        </motion.div>

        <motion.div className="home-visual" variants={item}>
          <div className="arch" aria-hidden="true" />
          <div className="last-card">
            {result ? (
              <>
                <Ring value={result.skinType.confidence ?? 0.8} size={78} stroke={8} />
                <div>
                  <h3>Dernière analyse</h3>
                  <p>Peau estimée : <strong>{result.skinType.label}</strong></p>
                  <div className="mini-tags">
                    {result.concerns.slice(0, 2).map((c) => (
                      <span key={c.id} className={`tag ${levelClass(c.score)}`}>{c.label} · {levelLabel(c.score)} ({pct(c.score)}%)</span>
                    ))}
                  </div>
                  <Link to="/results" className="btn-link">Voir le détail <ArrowRight size={15} /></Link>
                </div>
              </>
            ) : (
              <div>
                <h3>Prête pour commencer ?</h3>
                <p>Votre première analyse apparaîtra ici.</p>
              </div>
            )}
          </div>
        </motion.div>
      </section>

      <section className="steps-row">
        {steps.map(({ to, icon: Icon, title, text, done }, i) => (
          <motion.div key={to} variants={item}>
            <Link to={to} className={`step-card${i === currentIndex ? " current" : ""}`}>
              <span className="step-num">0{i + 1}</span>
              <span className="step-ico"><Icon size={22} /></span>
              <h3>{title}</h3>
              <p>{text}</p>
              <div className="step-foot">
                {done
                  ? <span className="badge ok"><CheckCircle2 size={14} /> Terminé</span>
                  : <span className={`badge${i === currentIndex ? " now" : ""}`}>{i === currentIndex ? "À faire maintenant" : "À venir"}</span>}
                <ArrowRight size={18} />
              </div>
            </Link>
          </motion.div>
        ))}
      </section>
    </motion.div>
  );
}