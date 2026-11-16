
import { useRef, useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import Webcam from "react-webcam";
import { motion, AnimatePresence } from "framer-motion";
import {
  Camera,
  Upload,
  X,
  VideoOff,
  ScanFace,
  Loader2,
  AlertTriangle,
  Check
} from "lucide-react";

import { useAuth } from "../context/AuthContext";
import { useAnalysis } from "../context/AnalysisContext";
import { loadPrefs } from "../services/prefs";
import { analyzeFaces } from "../services/analysis";
import {
  useCameras,
  cameraErrorMessage,
  VIRTUAL
} from "../hooks/useCameras";

const MIN = 1;
const RECOMMENDED = 3;
const MAX = 5;

const ANGLES = [
  { label: "Face", hint: "Regardez droit devant vous" },
  { label: "Profil gauche", hint: "Tournez doucement la tête vers la gauche" },
  { label: "Profil droit", hint: "Tournez doucement la tête vers la droite" },
  { label: "Au choix", hint: "Photo supplémentaire (optionnel)" },
  { label: "Au choix", hint: "Photo supplémentaire (optionnel)" }
];

const LOADING_STEPS = [
  "Détection du visage…",
  "Analyse par le modèle CNN…",
  "Calcul du profil cutané…",
  "Sélection des produits…"
];

export default function CameraPage() {
  const { user } = useAuth();

  const { images, setImages, setResult } = useAnalysis();

  const navigate = useNavigate();

  const {
    devices,
    deviceId,
    setDeviceId,
    refresh
  } = useCameras();

  const webcamRef = useRef(null);
  const fileRef = useRef(null);

  const [cameraOn, setCameraOn] = useState(false);
  const [ready, setReady] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [flash, setFlash] = useState(false);
  const [consent, setConsent] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadStep, setLoadStep] = useState(0);
  const [error, setError] = useState("");

  const full = images.length >= MAX;

  const current = ANGLES[
    Math.min(images.length, MAX - 1)
  ];

  const selected = devices.find(
    (d) => d.id === deviceId
  );

  // Animation de chargement
  useEffect(() => {
    if (!loading) return;

    setLoadStep(0);

    const t = setInterval(() => {
      setLoadStep((s) =>
        Math.min(s + 1, LOADING_STEPS.length - 1)
      );
    }, 450);

    return () => clearInterval(t);
  }, [loading]);

  // Ouvrir la caméra
  const openCamera = async () => {
    setCameraError("");
    setReady(false);

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "La caméra nécessite https:// ou localhost. Importez des photos à la place."
      );
      return;
    }

    await refresh();
    setCameraOn(true);
  };

  // Capturer une photo
  const capture = useCallback(() => {
    if (full || !ready) return;

    const shot = webcamRef.current?.getScreenshot();

    if (!shot) return;

    setFlash(true);

    setTimeout(() => setFlash(false), 180);

    setImages((prev) => [...prev, shot]);
  }, [full, ready, setImages]);

  // Importer des photos
  const handleFiles = (e) => {
    const files = Array.from(e.target.files).slice(
      0,
      MAX - images.length
    );

    files.forEach((file) => {
      const reader = new FileReader();

      reader.onload = () => {
        setImages((prev) =>
          prev.length < MAX
            ? [...prev, reader.result]
            : prev
        );
      };

      reader.readAsDataURL(file);
    });

    e.target.value = "";
  };

  // Supprimer une photo
  const remove = (i) => {
    setImages(
      images.filter((_, idx) => idx !== i)
    );
  };

  // ANALYSE ET REDIRECTION AUTOMATIQUE
  const analyze = async () => {
    if (loading || images.length < MIN || !consent) {
      return;
    }

    setError("");
    setLoading(true);
    setLoadStep(0);

    try {
      // Lancer l'analyse CNN
      const result = await analyzeFaces(
        images,
        loadPrefs(user.email)
      );

      // Vérifier et enregistrer les résultats
      if (!result) {
        throw new Error(
          "Aucun résultat retourné par l'analyse."
        );
      }

      setResult(result);

      // Fermer la caméra
      setCameraOn(false);

      // REDIRECTION AUTOMATIQUE
      navigate("/results", { replace: true });

    } catch (err) {
      console.error("Erreur analyse :", err);

      setError(
        err.response?.data?.detail ||
        err.message ||
        "Erreur pendant l'analyse"
      );

    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h1 className="page-title">
        Analyse du visage
      </h1>

      <p className="muted">
        Visage nu, bonne lumière naturelle, sans filtre.
        Prenez de {MIN} à {MAX} photos.
        Trois angles (face, profil gauche, profil droit)
        donnent un résultat plus précis.
      </p>

      {/* SECTION CAMERA */}
      <section className="card">

        <div className="angle-steps">
          {ANGLES.slice(0, 3).map((a, i) => (
            <div
              key={a.label}
              className={`angle ${
                images.length > i
                  ? "done"
                  : images.length === i
                  ? "now"
                  : ""
              }`}
            >
              <span>
                {images.length > i
                  ? <Check size={14} />
                  : i + 1}
              </span>
              {a.label}
            </div>
          ))}
        </div>

        {cameraOn ? (
          <>
            <div className="cam-select">
              <label htmlFor="cam">
                Caméra
              </label>

              <select
                id="cam"
                value={deviceId}
                onChange={(e) => {
                  setReady(false);
                  setCameraError("");
                  setDeviceId(e.target.value);
                }}
              >
                {devices.map((d) => (
                  <option
                    key={d.id}
                    value={d.id}
                  >
                    {d.label}
                    {d.virtual ? " (virtuelle)" : ""}
                  </option>
                ))}
              </select>
            </div>

            {selected && VIRTUAL.test(selected.label) && (
              <p className="warn">
                <AlertTriangle size={16} />
                Caméra virtuelle sélectionnée :
                elle affiche souvent un écran noir.
                Choisissez votre webcam réelle.
              </p>
            )}

            <div className="cam-stage">
              <Webcam
                key={deviceId}
                ref={webcamRef}
                audio={false}
                screenshotFormat="image/jpeg"
                screenshotQuality={0.92}
                videoConstraints={{
                  deviceId: deviceId
                    ? { exact: deviceId }
                    : undefined,
                  width: { ideal: 1280 },
                  height: { ideal: 720 }
                }}
                onUserMedia={() => {
                  setReady(true);
                  setCameraError("");
                }}
                onUserMediaError={(err) => {
                  setReady(false);
                  setCameraError(
                    cameraErrorMessage(err)
                  );
                }}
              />

              {ready && (
                <>
                  <svg
                    className="cam-oval"
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                  >
                    <ellipse
                      cx="50"
                      cy="50"
                      rx="27"
                      ry="40"
                    />
                  </svg>

                  <div className="scan-line" />

                  <i className="corner tl" />
                  <i className="corner tr" />
                  <i className="corner bl" />
                  <i className="corner br" />
                </>
              )}

              {!ready && !cameraError && (
                <div className="cam-overlay">
                  <Loader2 className="spin" size={32} />
                  Initialisation de la caméra…
                </div>
              )}

              {cameraError && (
                <div className="cam-overlay err">
                  <VideoOff size={34} />
                  {cameraError}
                </div>
              )}

              <span className={`status-pill ${ready ? "on" : ""}`}>
                {ready
                  ? "● Caméra prête"
                  : "○ En attente"}
              </span>

              <AnimatePresence>
                {flash && (
                  <motion.div
                    className="flash"
                    initial={{ opacity: 0.9 }}
                    animate={{ opacity: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.2 }}
                  />
                )}
              </AnimatePresence>
            </div>

            <p className="center hint">
              {full
                ? "Nombre maximum de photos atteint."
                : <>
                    <strong>{current.label}</strong>
                    {" · "}
                    {current.hint}
                  </>
              }
            </p>

            <div className="row center-row">
              <button
                className="shutter"
                onClick={capture}
                disabled={full || !ready}
                aria-label="Capturer"
              >
                <Camera size={26} />
              </button>
            </div>

            <div className="row center-row">
              <button
                className="btn-ghost"
                onClick={() => fileRef.current.click()}
                disabled={full}
              >
                <Upload size={16} />
                Importer
              </button>

              <button
                className="btn-ghost"
                onClick={() => setCameraOn(false)}
              >
                Fermer la caméra
              </button>
            </div>
          </>
        ) : (
          <div className="cam-empty">
            <span className="cam-empty-icon">
              <ScanFace size={46} strokeWidth={1.4} />
            </span>

            <p>
              Activez votre caméra ou importez
              des photos de votre visage.
            </p>

            <div className="row center-row">
              <button
                className="btn"
                onClick={openCamera}
                disabled={full}
              >
                <Camera size={18} />
                Ouvrir la caméra
              </button>

              <button
                className="btn-ghost"
                onClick={() => fileRef.current.click()}
                disabled={full}
              >
                <Upload size={16} />
                Importer des photos
              </button>
            </div>

            {cameraError && (
              <p className="error center">
                {cameraError}
              </p>
            )}
          </div>
        )}

        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={handleFiles}
        />
      </section>

      {/* PHOTOS SELECTIONNEES */}
      <section className="card">
        <h3>
          Photos
          {" "}
          <span className="count">
            {images.length}/{MAX}
          </span>
        </h3>

        {images.length === 0 ? (
          <p className="muted">
            Aucune photo pour le moment.
          </p>
        ) : (
          <div className="thumbs">
            <AnimatePresence>
              {images.map((src, i) => (
                <motion.div
                  className="thumb"
                  key={src.slice(-40) + i}
                  layout
                  initial={{
                    opacity: 0,
                    scale: 0.7
                  }}
                  animate={{
                    opacity: 1,
                    scale: 1
                  }}
                  exit={{
                    opacity: 0,
                    scale: 0.6
                  }}
                >
                  <img
                    src={src}
                    alt={`Visage ${i + 1}`}
                  />

                  <span>
                    {ANGLES[i]?.label || "Photo"}
                  </span>

                  <button
                    type="button"
                    onClick={() => remove(i)}
                    aria-label="Supprimer"
                  >
                    <X size={14} />
                  </button>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        )}
      </section>

      {/* CONSENTEMENT */}
      <label className="consent">
        <input
          type="checkbox"
          checked={consent}
          onChange={(e) =>
            setConsent(e.target.checked)
          }
        />

        <span>
          J'accepte que mes photos soient analysées
          pour estimer mes caractéristiques cutanées
          visibles (usage cosmétique, pas de diagnostic médical).
        </span>
      </label>

      {/* ERREUR */}
      {error && (
        <p className="error">
          {error}
        </p>
      )}

      {/* BOUTON ANALYSE */}
      <button
        className="btn big"
        onClick={analyze}
        disabled={
          images.length < MIN ||
          !consent ||
          loading
        }
      >
        {loading ? (
          <>
            <Loader2 className="spin" size={20} />
            Analyse en cours...
          </>
        ) : (
          <>
            <ScanFace size={20} />
            Analyser mes photos
          </>
        )}
      </button>

      {images.length === 0 && (
        <p className="muted small center">
          Ajoutez au moins une photo pour lancer l'analyse.
        </p>
      )}

      {images.length > 0 &&
        images.length < RECOMMENDED && (
          <p className="muted small center">
            Astuce : une photo de face et deux de profil
            donnent une analyse plus précise.
          </p>
        )
      }

      {/* ANIMATION ANALYSE */}
      <AnimatePresence>
        {loading && (
          <motion.div
            className="loading-overlay"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <div className="loader-card">
              <div className="scan-orb">
                <ScanFace size={42} />
              </div>

              <h3>
                Analyse en cours
              </h3>

              <AnimatePresence mode="wait">
                <motion.p
                  key={loadStep}
                  initial={{
                    opacity: 0,
                    y: 8
                  }}
                  animate={{
                    opacity: 1,
                    y: 0
                  }}
                  exit={{
                    opacity: 0,
                    y: -8
                  }}
                >
                  {LOADING_STEPS[loadStep]}
                </motion.p>
              </AnimatePresence>

              <div className="bar">
                <motion.div
                  className="bar-fill"
                  animate={{
                    width: `${
                      ((loadStep + 1) /
                        LOADING_STEPS.length) * 100
                    }%`
                  }}
                />
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
