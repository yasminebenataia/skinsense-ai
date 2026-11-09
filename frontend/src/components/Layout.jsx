import { Outlet, useLocation } from "react-router-dom";
import { motion } from "framer-motion";
import Navbar from "./Navbar";

export default function Layout() {
  const { pathname } = useLocation();
  return (
    <>
      <div className="bg-blobs" aria-hidden="true"><i /><i /><i /></div>
      <Navbar />
      <main className="container">
          <motion.div
            key={pathname}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25 }}
          >
            <Outlet />
          </motion.div>
      </main>
      <footer className="footer">
        SkinSense AI analyse des caractéristiques visibles à des fins cosmétiques. Ce n'est pas un diagnostic médical :
        consultez un dermatologue en cas de doute.
      </footer>
    </>
  );
}
