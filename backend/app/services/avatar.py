"""Stockage des photos de profil.

Les photos sont enregistrées dans uploads/avatars/ (et seulement là : le reste de
uploads/ contient les photos d'analyse, qui ne doivent jamais être publiques).
"""
import secrets
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import settings

AVATAR_DIR = Path(settings.upload_dir) / "avatars"
AVATAR_DIR.mkdir(parents=True, exist_ok=True)

AVATAR_SIZE = 512
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


def save_avatar(file: UploadFile, user_id: int) -> str:
    """Valide l'image, la recadre en carré 512x512 (JPEG) et renvoie le nom du fichier."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Format non supporté (JPEG, PNG ou WebP).")

    data = file.file.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image trop volumineuse (8 Mo max).")

    try:
        img = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGBA")
        background = Image.new("RGB", img.size, "white")  # remplace la transparence
        background.paste(img, mask=img.getchannel("A"))
        img = ImageOps.fit(background, (AVATAR_SIZE, AVATAR_SIZE))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    # Nom aléatoire : évite le cache du navigateur et rend l'URL non devinable
    name = f"user_{user_id}_{secrets.token_hex(6)}.jpg"
    img.save(AVATAR_DIR / name, "JPEG", quality=88, optimize=True)
    return name


def delete_avatar(name: str | None) -> None:
    if name:
        (AVATAR_DIR / Path(name).name).unlink(missing_ok=True)