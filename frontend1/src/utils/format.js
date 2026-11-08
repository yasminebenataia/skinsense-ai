export const pct = (x) => Math.round(x * 100);
export const levelLabel = (score) => (score >= 0.66 ? "élevé" : score >= 0.33 ? "modéré" : "faible");
export const levelClass = (score) => (score >= 0.66 ? "high" : score >= 0.33 ? "mid" : "low");
