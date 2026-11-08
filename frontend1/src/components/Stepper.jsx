import { Link } from "react-router-dom";
import { Check } from "lucide-react";

export default function Stepper({ steps }) {
  return (
    <div className="stepper">
      {steps.map((s, i) => (
        <Link to={s.to} key={s.label} className={`step ${s.done ? "done" : ""}`}>
          <span className="step-dot">{s.done ? <Check size={16} /> : i + 1}</span>
          <span className="step-label">{s.label}</span>
        </Link>
      ))}
    </div>
  );
}
