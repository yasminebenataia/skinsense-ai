export const DEFAULT_PREFS = {
  goals: [],
  other: "",
  texture: "",
  budget: "",
  sensitivities: [],
  avoid: "",
  age: "",
  sun: "",
};
const key = (email) => `skinsense_prefs_${email}`;

export const hasSavedPrefs = (email) => !!localStorage.getItem(key(email));
export const loadPrefs = (email) => ({
  ...DEFAULT_PREFS,
  ...JSON.parse(localStorage.getItem(key(email)) || "{}"),
});
export const savePrefs = (email, prefs) =>
  localStorage.setItem(key(email), JSON.stringify(prefs));
