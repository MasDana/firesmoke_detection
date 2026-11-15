
from pathlib import Path
from io import BytesIO

from fastapi import HTTPException, UploadFile # type: ignore
from PIL import Image, UnidentifiedImageError

from app.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE


async def validate_image(file: UploadFile):
    # Validasi ekstensi file
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Format gambar harus PNG, JPG, atau JPEG."
        )

    # Baca isi file
    contents = await file.read()

    # Validasi file kosong
    if not contents:
        raise HTTPException(
            status_code=400,
            detail="File gambar tidak boleh kosong."
        )

    # Validasi ukuran file
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar maksimal 10 MB."
        )

    # Validasi apakah gambar dapat dibaca
    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents)).convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="File gambar tidak valid atau gagal dibaca."
        )

    return image
