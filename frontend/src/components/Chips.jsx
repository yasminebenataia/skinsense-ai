import { Check } from "lucide-react";

// Sélecteur à choix multiple (multiple) ou unique, sous forme de pastilles
export default function Chips({ options, value, onChange, multiple = false }) {
  const isActive = (id) => (multiple ? value.includes(id) : value === id);
  const toggle = (id) => {
    if (multiple) onChange(value.includes(id) ? value.filter((v) => v !== id) : [...value, id]);
    else onChange(value === id ? "" : id);
  };
  return (
    <div className="chips">
      {options.map((o) => (
        <button type="button" key={o.id} className={`chip ${isActive(o.id) ? "active" : ""}`} onClick={() => toggle(o.id)}>
          {isActive(o.id) && <Check size={14} />} {o.label}
        </button>
      ))}
    </div>
  );
}
