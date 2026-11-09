import { useEffect } from "react";
import { Link } from "react-router-dom";
import { motion, useMotionValue, useSpring, useTransform } from "framer-motion";
import { SlidersHorizontal, ScanFace, Sprout, ArrowRight, CheckCircle2, Sparkles } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import { hasSavedPrefs } from "../services/prefs";
import { levelLabel, levelClass, pct } from "../utils/format";
import Ring from "../components/Ring";

const container = { hidden: {}, show: { transition: { staggerChildren: 0.12, delayChildren: 0.1 } } };
const item = {
  hidden: { opacity: 0, y: 24 },
  show: { opacity: 1, y: 0, transition: { duration: 0.6, ease: [0.22, 1, 0.36, 1] } },
};

function GlassTile({ to, icon: Icon, title, text, done, current, index }) {
  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    e.currentTarget.style.setProperty("--mx", `${e.clientX - r.left}px`);
    e.currentTarget.style.setProperty("--my", `${e.clientY - r.top}px`);
  };

  return (
    <motion.div variants={item} whileHover={{ y: -8 }} whileTap={{ scale: 0.98 }}>
      <Link
        to={to}
        onMouseMove={onMove}
        className={`glass-tile${current ? " current" : ""}${done ? " is-done" : ""}`}
      >
        <span className="tile-num">0{index + 1}</span>
        <span className="glass-ico"><Icon size={22} /></span>
        <h3>{title}</h3>
        <p>{text}</p>
        <span className="tile-foot">
          {done ? (
            <span className="badge-glass ok"><CheckCircle2 size={14} /> Terminé</span>
          ) : current ? (
            <span className="badge-glass now">Prochaine étape</span>
          ) : (
            <span className="badge-glass">À faire</span>
          )}
          <ArrowRight size={18} className="tile-arrow" />
        </span>
      </Link>
    </motion.div>
  );
}

export default function Home() {
  const { user } = useAuth();
  const { result, images } = useAnalysis();
  const prefsDone = hasSavedPrefs(user.email);

  const steps = [
    { done: prefsDone },
    { done: images.length >= 3 || !!result },
    { done: !!result },
  ];
  const doneCount = steps.filter((s) => s.done).length;
  const currentIndex = steps.findIndex((s) => !s.done);

  const tiles = [
    { to: "/preferences", icon: SlidersHorizontal, title: "Mes préférences", text: "Objectif, texture, budget, sensibilités." },
    { to: "/camera", icon: ScanFace, title: "Analyser mon visage", text: "3 à 5 photos avec votre caméra." },
    { to: "/results", icon: Sprout, title: "Mes recommandations", text: "Type de peau et produits adaptés." },
  ];

  /* parallaxe douce de l'image de fond */
  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const bgX = useSpring(useTransform(mx, [-1, 1], [14, -14]), { stiffness: 60, damping: 20 });
  const bgY = useSpring(useTransform(my, [-1, 1], [10, -10]), { stiffness: 60, damping: 20 });

  useEffect(() => {
    const onMove = (e) => {
      mx.set((e.clientX / window.innerWidth) * 2 - 1);
      my.set((e.clientY / window.innerHeight) * 2 - 1);
    };
    window.addEventListener("mousemove", onMove);
    document.body.classList.add("home-page");
    return () => {
      window.removeEventListener("mousemove", onMove);
      document.body.classList.remove("home-page");
    };
  }, [mx, my]);

  return (
    <>
      {/* image de fond pleine page */}
      <div className="home-bg" aria-hidden="true">
        <motion.div className="home-bg-img" style={{ x: bgX, y: bgY }} />
      </div>

      <motion.div className="home" variants={container} initial="hidden" animate="show">
        <div className="home-main">
          <motion.section variants={item} className="home-hero">
            <span className="hero-pill"><Sparkles size={14} /> Analyse de peau par IA</span>
            <h1>
              Bonjour {user.name}{" "}
              <motion.span
                className="wave"
                animate={{ rotate: [0, 16, -8, 16, 0] }}
                transition={{ duration: 1.8, repeat: Infinity, repeatDelay: 2.5 }}
              >
                
              </motion.span>
            </h1>
            <p>Complétez les 3 étapes pour obtenir une routine cosmétique adaptée à votre peau.</p>

            <div className="hero-actions">
              <Link to={prefsDone ? "/camera" : "/preferences"} className="btn light cta">
                {prefsDone ? "Lancer l'analyse" : "Commencer"}
                <motion.span
                  className="cta-arrow"
                  animate={{ x: [0, 5, 0] }}
                  transition={{ duration: 1.4, repeat: Infinity }}
                >
                  <ArrowRight size={18} />
                </motion.span>
              </Link>

              <div className="hero-progress" title={`${doneCount} étape(s) sur 3`}>
                <span className="dots">
                  {steps.map((s, i) => (
                    <i key={i} className={s.done ? "on" : ""} />
                  ))}
                </span>
                {doneCount}/3 étapes
              </div>
            </div>
          </motion.section>

          <motion.aside variants={item} className="home-side">
            {result ? (
              <div className="glass-light last-result">
                <Ring value={result.skinType.confidence ?? 0.8} size={88} />
                <div>
                  <span className="mini-title">Dernière analyse</span>
                  <p className="skin-line">Type de peau estimé : <strong>{result.skinType.label}</strong></p>
                  <div className="mini-tags">
                    {result.concerns.slice(0, 3).map((c) => (
                      <span key={c.id} className={`tag ${levelClass(c.score)}`}>
                        {c.label} · {levelLabel(c.score)} ({pct(c.score)}%)
                      </span>
                    ))}
                  </div>
                  <Link to="/results" className="btn-link">Voir le détail <ArrowRight size={16} /></Link>
                </div>
              </div>
            ) : (
              <div className="scan-frame" aria-hidden="true">
                <i className="corner tl" /><i className="corner tr" />
                <i className="corner bl" /><i className="corner br" />
                <ScanFace size={84} strokeWidth={1.1} />
                <span className="scan-line" />
              </div>
            )}
          </motion.aside>
        </div>

        <div className="home-tiles">
          {tiles.map((t, i) => (
            <GlassTile
              key={t.to}
              {...t}
              index={i}
              done={steps[i].done}
              current={i === currentIndex}
            />
          ))}
        </div>
      </motion.div>
    </>
  );
}