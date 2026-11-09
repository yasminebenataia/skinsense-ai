import api from "./api";

// L'API renvoie un chemin relatif (/avatars/xxx.jpg) : on le complète avec l'adresse du backend.
export const avatarSrc = (user) => (user?.avatarUrl ? `${api.defaults.baseURL}${user.avatarUrl}` : null);

// Les champs de mot de passe ne sont envoyés que si un nouveau mot de passe est saisi.
export async function updateProfile({ name, bio, currentPassword, newPassword }) {
  const payload = { name, bio };
  if (newPassword) {
    payload.current_password = currentPassword;
    payload.new_password = newPassword;
  }
  const { data } = await api.put("/api/profile", payload);
  return data;
}

export async function uploadAvatar(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/api/profile/avatar", form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function removeAvatar() {
  const { data } = await api.delete("/api/profile/avatar");
  return data;
}