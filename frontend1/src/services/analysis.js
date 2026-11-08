import api from "./api";
import { mockAnalysis } from "./recommend";

const USE_MOCK = import.meta.env.VITE_USE_MOCK !== "false";

function dataUrlToBlob(dataUrl) {
  const [head, body] = dataUrl.split(",");
  const mime = head.match(/:(.*?);/)[1];
  const bin = atob(body);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

/**
 * Contrat attendu du backend : POST /api/analyze  (multipart/form-data)
 *   files        : 1..5 images (champ répété)
 *   preferences  : JSON string (goals, texture, budget, sensitivities, avoid, ...)
 * Réponse JSON :
 *   {
 *     skinType: { id: "oily|normal|dry", label, confidence },
 *     concerns: [{ id, label, score (0..1) }],
 *     needs: ["nettoyage doux", ...],
 *     recommendations: [{ id, name, category, texture, price, score (0..1),
 *                         reasons: [...], description, ingredients: [...] }]
 *   }
 */
export async function analyzeFaces(images, prefs) {
  if (USE_MOCK) {
    await new Promise((r) => setTimeout(r, 1500));
    return mockAnalysis(prefs);
  }
  const fd = new FormData();
  images.forEach((img, i) => fd.append("files", dataUrlToBlob(img), `face_${i}.jpg`));
  fd.append("preferences", JSON.stringify(prefs));
  const { data } = await api.post("/api/analyze", fd);
  return data;
}
