"""Page images of a Polona issue through IIIF (public-domain issues only)."""
import time

import requests

CONTENTS_URL = "https://polona.pl/api/library-object-query/digital-objects/{}/contents"
PAUSE_S = 3.0


def page_services(object_id: str) -> list[str]:
    """IIIF base URLs of the issue's pages, in page order."""
    r = requests.get(CONTENTS_URL.format(object_id), timeout=60)
    r.raise_for_status()
    time.sleep(PAUSE_S)
    data = r.json()
    if data.get("copyrightProtected"):
        raise PermissionError(f"{object_id} is copyright-protected; images are not downloaded")
    pages = next((p for p in data.get("pages", []) if p.get("isDefault")),
                 (data.get("pages") or [None])[0])
    if not pages:
        return []
    return [c["iiifImageAPIManifest"].removesuffix("/info.json")
            for c in pages["content"] if c.get("iiifImageAPIManifest")]


def download_page(service: str, dest, width: int | None = None) -> tuple[int, int]:
    """Save one page as JPEG, `width` px wide (None = full size); returns (w, h)."""
    from io import BytesIO

    from PIL import Image

    size = f"{width}," if width else "max"
    r = requests.get(f"{service}/full/{size}/0/default.jpg", timeout=180)
    if r.status_code == 400 and width:
        # IIIF 3 refuses to upscale: the scan is narrower than `width`, take it as is.
        time.sleep(PAUSE_S)
        r = requests.get(f"{service}/full/max/0/default.jpg", timeout=180)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise ValueError(f"not an image: {r.headers.get('content-type')}")
    with open(dest, "wb") as f:
        f.write(r.content)
    time.sleep(PAUSE_S)
    return Image.open(BytesIO(r.content)).size
