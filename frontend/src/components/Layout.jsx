import { Link, Outlet, useLocation } from "react-router-dom";
import { motion } from "framer-motion";
import { Sparkles, ShieldCheck } from "lucide-react";
import Navbar from "./Navbar";

const FOOTER_LINKS = [
  { to: "/", label: "Accueil" },
  { to: "/preferences", label: "Mes préférences" },
  { to: "/camera", label: "Analyser mon visage" },
  { to: "/results", label: "Mes recommandations" },
  { to: "/profile", label: "Mon profil" },
];

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <div>
          <div className="brand">
            <span className="brand-icon"><Sparkles size={16} /></span>
            <span>SkinSense <b>AI</b></span>
          </div>
          <p className="footer-about">
            Analyse de peau par intelligence artificielle : à partir de vos photos et de vos préférences,
            SkinSense AI estime votre type de peau et vous propose une routine cosmétique expliquée.
          </p>
        </div>

        <nav aria-label="Pied de page">
          <h4>Navigation</h4>
          <ul className="footer-links">
            {FOOTER_LINKS.map(({ to, label }) => (
              <li key={to}><Link to={to}>{label}</Link></li>
            ))}
          </ul>
        </nav>

        <div className="footer-disclaimer">
          <ShieldCheck size={20} />
          <div>
            <strong>Usage cosmétique uniquement</strong>
            SkinSense AI analyse des caractéristiques visibles. Ce n'est pas un diagnostic médical :
            consultez un dermatologue en cas de doute.
          </div>
        </div>
      </div>

      <div className="footer-bottom">
        <div>
          <span>© {new Date().getFullYear()} SkinSense AI. Tous droits réservés.</span>
          <span>Vos photos servent uniquement à l'analyse cosmétique.</span>
        </div>
      </div>
    </footer>
  );
}

export default function Layout() {
  const { pathname } = useLocation();
  return (
    <>
      <Navbar />
      <main className={`container${pathname === "/" || pathname === "/preferences" ? " wide" : ""}`}>
        <motion.div
          key={pathname}
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25 }}
        >
          <Outlet />
        </motion.div>
      </main>
      <Footer />
    </>
  );
}