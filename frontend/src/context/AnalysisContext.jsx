import { createContext, useContext, useState } from "react";

const AnalysisContext = createContext(null);

// Photos et résultat gardés en mémoire uniquement (jamais dans localStorage)
export function AnalysisProvider({ children }) {
  const [images, setImages] = useState([]);
  const [result, setResult] = useState(null);
  const reset = () => {
    setImages([]);
    setResult(null);
  };
  return (
    <AnalysisContext.Provider value={{ images, setImages, result, setResult, reset }}>
      {children}
    </AnalysisContext.Provider>
  );
}

export const useAnalysis = () => useContext(AnalysisContext);
