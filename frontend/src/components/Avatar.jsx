import { useEffect, useState } from "react";
import { avatarSrc } from "../services/profile";
import "../profile.css";

// photo : undefined = photo de l'utilisateur, une URL = aperçu, false = aucune photo
export default function Avatar({ user, photo, size = 34 }) {
  const src = photo === undefined ? avatarSrc(user) : photo || null;
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    setBroken(false);
  }, [src]);

  return (
    <span className="avatar" style={{ width: size, height: size, fontSize: Math.round(size * 0.42) }}>
      {src && !broken ? (
        <img src={src} alt={user?.name || "Profil"} onError={() => setBroken(true)} />
      ) : (
        user?.name?.[0]?.toUpperCase() || "U"
      )}
    </span>
  );
}