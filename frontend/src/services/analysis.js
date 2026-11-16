import api from "./api";
import { mockAnalysis } from "./recommend";

// Le mock n'est actif que si VITE_USE_MOCK=true
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

function dataUrlToBlob(dataUrl) {
  const [head, body] = dataUrl.split(",");
  const mime = head.match(/:(.*?);/)[1];
  const bin = atob(body);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

export async function analyzeFaces(images, prefs) {
  if (USE_MOCK) {
    await new Promise((r) => setTimeout(r, 1500));
    return mockAnalysis(prefs);
  }
  const fd = new FormData();
  images.forEach((img, i) => fd.append("files", dataUrlToBlob(img), `face_${i}.jpg`));
  fd.append("preferences", JSON.stringify(prefs));
  const { data } = await api.post("/api/analyze", fd, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}