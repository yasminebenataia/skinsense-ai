import { useId } from "react";
import { motion } from "framer-motion";

// Anneau de score (value entre 0 et 1), aux couleurs pastel du thème
export default function Ring({ value = 0, size = 80, stroke = 8 }) {
  const gradId = useId().replace(/:/g, "");
  const v = Math.max(0, Math.min(1, value));
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const mid = size / 2;

  return (
    <div className="ring" style={{ width: size, height: size, fontSize: Math.max(12, size / 5.5) }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#e9b5a6" />
            <stop offset="100%" stopColor="#a85a5c" />
          </linearGradient>
        </defs>
        <circle cx={mid} cy={mid} r={r} fill="none" stroke="#f6e6df" strokeWidth={stroke} />
        <motion.circle
          cx={mid} cy={mid} r={r} fill="none" stroke={`url(#${gradId})`} strokeWidth={stroke}
          strokeLinecap="round" strokeDasharray={c}
          transform={`rotate(-90 ${mid} ${mid})`}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - v) }}
          transition={{ duration: 1, ease: "easeOut" }}
        />
      </svg>
      <span className="ring-label">{Math.round(v * 100)}%</span>
    </div>
  );
}