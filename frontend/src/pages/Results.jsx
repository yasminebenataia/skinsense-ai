import { useEffect, useState } from "react";
import { Link, Navigate } from "react-router-dom";
import { motion } from "framer-motion";
import { Heart, ChevronDown, RotateCcw, SlidersHorizontal, CheckCircle2, Info, Droplet, Banknote } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import { loadFavorites, fetchFavorites, toggleFavorite } from "../services/favorites";
import { pct, levelLabel, levelClass } from "../utils/format";
import Ring from "../components/Ring";

const container = { hidden: {}, show: { transition: { staggerChildren: 0.08 } } };
const item = { hidden: { opacity: 0, y: 18 }, show: { opacity: 1, y: 0 } };
const TEXTURE_LABEL = { gel: "Gel", creme: "Crème", fluide: "Fluide" };

function ProductCard({ p, rank, isFav, onFav }) {
  const [open, setOpen] = useState(false);
  return (
    <motion.div variants={item} className="card product" whileHover={{ y: -4 }}>
      {rank === 0 && <span className="best">Meilleur choix</span>}
      <div className="product-head">
        <div>
          <span className="badge">{p.category}</span>
          <h3>{p.name}</h3>
          <div className="meta">
            <span><Droplet size={14} /> {TEXTURE_LABEL[p.texture] || p.texture}</span>
            <span><Banknote size={14} /> {p.price} TND</span>
          </div>
        </div>
        <Ring value={p.score} size={74} stroke={7} />
      </div>
      <p className="why">Pourquoi ce produit ?</p>
      <ul className="reasons">
        {p.reasons.length ? p.reasons.map((r) => <li key={r}><CheckCircle2 size={15} /> {r}</li>) : <li><Info size={15} /> Correspondance partielle</li>}
      </ul>
      <motion.div initial={false} animate={{ height: open ? "auto" : 0, opacity: open ? 1 : 0 }} className="collapse">
        <div className="details">
          <p>{p.description}</p>
          <p className="small"><strong>Ingrédients :</strong> {p.ingredients.join(", ")}</p>
        </div>
      </motion.div>
      <div className="row">
        <button className="btn" onClick={() => setOpen(!open)}>
          {open ? "Masquer" : "Voir le produit"} <ChevronDown size={16} className={open ? "rot" : ""} />
        </button>
        <button className={`btn-ghost fav ${isFav ? "on" : ""}`} onClick={onFav}>
          <Heart size={16} fill={isFav ? "currentColor" : "none"} /> {isFav ? "Dans les favoris" : "Favoris"}
        </button>
      </div>
    </motion.div>
  );
}

export default function Results() {
  const { user } = useAuth();
  const { result } = useAnalysis();
  const [favs, setFavs] = useState(loadFavorites(user.email)); // cache, affiché tout de suite

  // Charge les favoris enregistrés en base (source de vérité)
  useEffect(() => {
    let alive = true;
    fetchFavorites(user.email).then((f) => alive && setFavs(f));
    return () => {
      alive = false;
    };
  }, [user.email]);

  const handleFav = async (id) => {
    setFavs((f) => (f.includes(id) ? f.filter((x) => x !== id) : [...f, id])); // réponse immédiate
    try {
      setFavs(await toggleFavorite(user.email, id));
    } catch {
      setFavs(await fetchFavorites(user.email)); // échec : on revient à l'état du serveur
    }
  };

  if (!result) return <Navigate to="/camera" replace />;

  return (
    <motion.div variants={container} initial="hidden" animate="show">
      <motion.h1 variants={item} className="page-title">Vos résultats</motion.h1>
      {result.simulated && (
        <motion.p variants={item} className="notice"><Info size={16} /> Mode démonstration : résultats simulés (backend non connecté).</motion.p>
      )}

      <motion.section variants={item} className="card skin-card">
        <Ring value={result.skinType.confidence ?? 0.8} size={110} stroke={10} />
        <div>
          <span className="pill">Type de peau estimé</span>
          <p className="big-text">{result.skinType.label}</p>
          <span className="muted small">Indice de confiance du modèle</span>
        </div>
      </motion.section>

      <motion.section variants={item} className="card">
        <h3>Caractéristiques visibles</h3>
        {result.concerns.map((c, i) => (
          <div key={c.id} className="concern">
            <div className="concern-top">
              <span>{c.label}</span>
              <span className={`level ${levelClass(c.score)}`}>{levelLabel(c.score)} · {pct(c.score)}%</span>
            </div>
            <div className="bar">
              <motion.div className={`bar-fill ${levelClass(c.score)}`} initial={{ width: 0 }}
                animate={{ width: `${pct(c.score)}%` }} transition={{ duration: 0.9, delay: 0.2 + i * 0.1, ease: "easeOut" }} />
            </div>
          </div>
        ))}
      </motion.section>

      <motion.section variants={item} className="card">
        <h3>Besoins cosmétiques</h3>
        <div className="chips">{result.needs.map((n) => <span key={n} className="chip active static">{n}</span>)}</div>
      </motion.section>

      <motion.h2 variants={item} className="section-h">Produits recommandés</motion.h2>
      {result.recommendations.map((p, i) => (
        <ProductCard key={p.id} p={p} rank={i} isFav={favs.includes(p.id)} onFav={() => handleFav(p.id)} />
      ))}

      <motion.div variants={item} className="row">
        <Link to="/camera" className="btn-ghost"><RotateCcw size={16} /> Nouvelle analyse</Link>
        <Link to="/preferences" className="btn-ghost"><SlidersHorizontal size={16} /> Modifier mes préférences</Link>
      </motion.div>
    </motion.div>
  );
}