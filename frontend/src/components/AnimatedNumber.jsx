import { useEffect, useState } from "react";
import { animate } from "framer-motion";

export default function AnimatedNumber({ value, duration = 1 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    const controls = animate(0, value, { duration, ease: "easeOut", onUpdate: (x) => setV(Math.round(x)) });
    return () => controls.stop();
  }, [value, duration]);
  return <>{v}</>;
}
