"""Browser rules for running untrusted HTML inside the Explorer file viewer."""

from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

MAX_PREVIEW_BYTES = 20 * 1024 * 1024
RAW_DOWNLOAD_CSP = "default-src 'none'; style-src 'unsafe-inline'; sandbox; frame-ancestors 'none'"
PREVIEW_SANDBOX = "allow-scripts"
PREVIEW_PERMISSIONS_POLICY = ", ".join(
    f"{feature}=()"
    for feature in (
        "accelerometer", "attribution-reporting", "autoplay", "bluetooth", "browsing-topics",
        "camera", "clipboard-read", "clipboard-write", "display-capture", "encrypted-media",
        "fullscreen", "gamepad", "geolocation", "gyroscope", "hid", "idle-detection", "local-fonts",
        "magnetometer", "microphone", "midi", "payment", "picture-in-picture", "publickey-credentials-get",
        "screen-wake-lock", "serial", "storage-access", "usb", "window-management", "xr-spatial-tracking",
    )
)


def is_preview_frame_request(headers: Mapping[str, str], *, allow_same_site: bool = False) -> bool:
    """Require browser fetch metadata. A separate development port counts as same-site."""
    lower = {name.lower(): value for name, value in headers.items()}
    sites = ("same-origin", "same-site") if allow_same_site else ("same-origin",)
    return lower.get("sec-fetch-dest") == "iframe" and lower.get("sec-fetch-site") in sites


def preview_csp(extra_ancestors: Sequence[str] = ()) -> str:
    """Let a self-contained page run scripts in an opaque origin, with no external resources."""
    ancestors = " ".join(("'self'", *extra_ancestors))
    return (
        "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; "
        "img-src data: blob:; media-src data: blob:; font-src data:; worker-src blob:; "
        "form-action 'none'; base-uri 'none'; "
        f"sandbox {PREVIEW_SANDBOX}; frame-ancestors {ancestors}"
    )


def preview_headers(extra_ancestors: Sequence[str] = ()) -> dict[str, str]:
    """Keep private pages out of caches and restrict embedding to the configured viewer."""
    return {
        "Content-Security-Policy": preview_csp(extra_ancestors),
        "Permissions-Policy": PREVIEW_PERMISSIONS_POLICY,
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cross-Origin-Resource-Policy": "same-site" if extra_ancestors else "same-origin",
        "X-Frame-Options": "SAMEORIGIN",
        "Cache-Control": "private, no-store",
    }


def is_html_object(object_url: str, content_type: str) -> bool:
    """Accept an HTML filename or an explicit HTML media type, ignoring its parameters."""
    return (urlsplit(object_url).path.lower().endswith((".html", ".htm"))
            or content_type.partition(";")[0].strip().lower() == "text/html")
