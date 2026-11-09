import { useState, useCallback, useEffect } from "react";

// Caméras virtuelles (OBS, etc.) : renvoient souvent un écran noir -> placées en dernier
export const VIRTUAL = /obs|virtual|snap camera|manycam|xsplit|streamlabs|droidcam|epoccam/i;

export function useCameras() {
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState("");

  const refresh = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) return false;
    try {
      // Demande la permission : sans elle, les noms des caméras sont vides
      const tmp = await navigator.mediaDevices.getUserMedia({ video: true });
      tmp.getTracks().forEach((t) => t.stop());
    } catch {
      /* l'erreur sera affichée à l'ouverture de la caméra */
    }
    const all = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const list = all
      .map((d, i) => ({ id: d.deviceId, label: d.label || `Caméra ${i + 1}`, virtual: VIRTUAL.test(d.label) }))
      .sort((a, b) => Number(a.virtual) - Number(b.virtual));
    setDevices(list);
    setDeviceId((cur) => (list.some((d) => d.id === cur) ? cur : list[0]?.id || ""));
    return list.length > 0;
  }, []);

  useEffect(() => {
    if (!navigator.mediaDevices?.addEventListener) return;
    navigator.mediaDevices.addEventListener("devicechange", refresh);
    return () => navigator.mediaDevices.removeEventListener("devicechange", refresh);
  }, [refresh]);

  return { devices, deviceId, setDeviceId, refresh };
}

export function cameraErrorMessage(err) {
  switch (err?.name) {
    case "NotAllowedError":
      return "Accès à la caméra refusé. Cliquez sur l'icône 🔒 à gauche de l'adresse et autorisez la caméra.";
    case "NotFoundError":
      return "Aucune caméra détectée. Branchez une webcam ou importez des photos.";
    case "NotReadableError":
      return "Caméra occupée ou inutilisable. Fermez OBS, Teams, Zoom ou Meet, puis choisissez une autre caméra.";
    case "OverconstrainedError":
      return "Cette caméra ne supporte pas la résolution demandée. Choisissez une autre caméra.";
    default:
      return "Impossible de démarrer la caméra. Choisissez une autre caméra ou importez des photos.";
  }
}
