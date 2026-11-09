import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlignLeft, Camera, Check, ChevronDown, Eye, EyeOff, KeyRound, Loader2, Lock, Mail, Trash2, User,
} from "lucide-react";
import Avatar from "../components/Avatar";
import { useAuth } from "../context/AuthContext";
import { removeAvatar, updateProfile, uploadAvatar } from "../services/profile";
import "../profile.css";

const MAX_BYTES = 8 * 1024 * 1024;
const TYPES = ["image/jpeg", "image/png", "image/webp"];
const BIO_MAX = 280;
const PWD_MIN = 6;

function Field({ id, label, icon: Icon, area = false, count, children }) {
  return (
    <div className="pf-group">
      <label htmlFor={id}>
        {label}
        {count && <span className="pf-count">{count}</span>}
      </label>
      <div className={`pf-field${area ? " area" : ""}`}>
        <Icon size={18} />
        {children}
      </div>
    </div>
  );
}

function PasswordField({ id, label, value, onChange, autoComplete }) {
  const [visible, setVisible] = useState(false);
  return (
    <div className="pf-group">
      <label htmlFor={id}>{label}</label>
      <div className="pf-field has-eye">
        <Lock size={18} />
        <input
          id={id}
          type={visible ? "text" : "password"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          autoComplete={autoComplete}
        />
        <button
          type="button"
          className="pf-eye"
          onClick={() => setVisible(!visible)}
          aria-label={visible ? "Masquer le mot de passe" : "Afficher le mot de passe"}
        >
          {visible ? <EyeOff size={18} /> : <Eye size={18} />}
        </button>
      </div>
    </div>
  );
}

export default function Profile() {
  const { user, updateUser } = useAuth();
  const navigate = useNavigate();
  const fileRef = useRef(null);

  const [name, setName] = useState(user.name || "");
  const [bio, setBio] = useState(user.bio || "");
  const [file, setFile] = useState(null); // nouvelle photo choisie, pas encore envoyée
  const [preview, setPreview] = useState(null); // aperçu local de cette photo
  const [removePhoto, setRemovePhoto] = useState(false);
  const [pwdOpen, setPwdOpen] = useState(false);
  const [currentPwd, setCurrentPwd] = useState("");
  const [newPwd, setNewPwd] = useState("");
  const [confirmPwd, setConfirmPwd] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  // Si le profil est resynchronisé avec le serveur (rechargement de la page), on remet les champs à jour
  useEffect(() => {
    setName(user.name || "");
    setBio(user.bio || "");
  }, [user.name, user.bio]);

  // Libère la mémoire de l'aperçu quand il change ou que la page se ferme
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const handleFile = (e) => {
    const chosen = e.target.files?.[0];
    e.target.value = ""; // permet de rechoisir le même fichier
    if (!chosen) return;
    if (!TYPES.includes(chosen.type)) return setError("Format non supporté (JPEG, PNG ou WebP).");
    if (chosen.size > MAX_BYTES) return setError("Image trop volumineuse (8 Mo max).");
    setError("");
    setFile(chosen);
    setRemovePhoto(false);
    setPreview(URL.createObjectURL(chosen));
  };

  const handleRemove = () => {
    setFile(null);
    setPreview(null);
    setRemovePhoto(true);
  };

  const togglePwd = () => {
    if (pwdOpen) {
      setCurrentPwd("");
      setNewPwd("");
      setConfirmPwd("");
    }
    setError("");
    setPwdOpen(!pwdOpen);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmedName = name.trim();
    const trimmedBio = bio.trim();
    if (!trimmedName) return setError("Le nom est obligatoire.");

    const wantsPwd = Boolean(currentPwd || newPwd || confirmPwd);
    if (wantsPwd) {
      if (!currentPwd) return setError("Saisissez votre mot de passe actuel.");
      if (newPwd.length < PWD_MIN) return setError(`Le nouveau mot de passe doit contenir au moins ${PWD_MIN} caractères.`);
      if (newPwd !== confirmPwd) return setError("Les deux nouveaux mots de passe ne correspondent pas.");
    }

    setError("");
    setSaving(true);
    try {
      const infoChanged = trimmedName !== user.name || trimmedBio !== (user.bio || "") || wantsPwd;
      if (infoChanged) {
        updateUser(
          await updateProfile({ name: trimmedName, bio: trimmedBio, currentPassword: currentPwd, newPassword: newPwd })
        );
      }
      if (file) updateUser(await uploadAvatar(file));
      else if (removePhoto && user.avatarUrl) updateUser(await removeAvatar());
      navigate("/");
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(typeof detail === "string" ? detail : "Enregistrement impossible. Réessayez.");
    } finally {
      setSaving(false);
    }
  };

  const photo = preview || (removePhoto ? false : undefined);
  const hasPhoto = Boolean(preview) || (Boolean(user.avatarUrl) && !removePhoto);

  return (
    <div className="pf-page">
      <form className="pf-card" onSubmit={handleSubmit} noValidate>
        <div className="pf-cover" aria-hidden="true" />

        <div className="pf-head">
          <div className="pf-avatar">
            <Avatar user={user} photo={photo} size={128} />
            <button
              type="button"
              className="pf-cam"
              onClick={() => fileRef.current?.click()}
              aria-label="Choisir une photo de profil"
              title="Choisir une photo"
            >
              <Camera size={18} />
            </button>
          </div>
          <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={handleFile} />
          <h1 className="pf-title">Mon profil</h1>
          {hasPhoto && (
            <button type="button" className="pf-remove" onClick={handleRemove}>
              <Trash2 size={15} /> Supprimer la photo
            </button>
          )}
        </div>

        <div className="pf-body">
          <h2 className="pf-section">Informations</h2>

          <Field id="pf-name" label="Nom" icon={User}>
            <input
              id="pf-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              maxLength={100}
              autoComplete="name"
            />
          </Field>

          <Field id="pf-email" label="Email" icon={Mail}>
            <input id="pf-email" value={user.email} disabled readOnly />
          </Field>

          <Field id="pf-bio" label="Bio" icon={AlignLeft} area count={`${bio.length}/${BIO_MAX}`}>
            <textarea
              id="pf-bio"
              value={bio}
              onChange={(e) => setBio(e.target.value)}
              maxLength={BIO_MAX}
              placeholder="Parlez un peu de vous et de votre peau…"
            />
          </Field>

          <h2 className="pf-section pf-section-sep">Sécurité</h2>

          <button type="button" className="pf-pwd-toggle" onClick={togglePwd} aria-expanded={pwdOpen}>
            <span><KeyRound size={18} /> Changer mon mot de passe</span>
            <ChevronDown size={18} className="chev" />
          </button>

          <AnimatePresence initial={false}>
            {pwdOpen && (
              <motion.div
                key="pwd"
                className="pf-pwd-panel"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.25 }}
              >
                <PasswordField id="pf-current" label="Mot de passe actuel" value={currentPwd} onChange={setCurrentPwd} autoComplete="current-password" />
                <PasswordField id="pf-new" label="Nouveau mot de passe" value={newPwd} onChange={setNewPwd} autoComplete="new-password" />
                <PasswordField id="pf-confirm" label="Confirmer le nouveau mot de passe" value={confirmPwd} onChange={setConfirmPwd} autoComplete="new-password" />
                <p className="pf-hint">{PWD_MIN} caractères minimum.</p>
              </motion.div>
            )}
          </AnimatePresence>

          {error && <p className="pf-error" role="alert">{error}</p>}

          <div className="pf-actions">
            <button type="button" className="btn-ghost" onClick={() => navigate("/")} disabled={saving}>
              Annuler
            </button>
            <button className="btn" type="submit" disabled={saving}>
              {saving ? <Loader2 className="spin" size={18} /> : <Check size={18} />}
              Modifier le profil
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}