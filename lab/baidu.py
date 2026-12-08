"""Explicitly selected Baidu OCR V2 comparison; no automatic fallback or retry."""
import base64
import binascii
from dataclasses import dataclass, field
from io import BytesIO
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

import numpy as np
from PIL import Image

from .engines import ErasureResult, validate_image
from .cancellation import check_cancel

TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
API_URL = "https://aip.baidubce.com/rest/2.0/ocr/v1/remove_handwriting_v2"
MAX_BODY = 4_000_000
MAX_RESPONSE = 64_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def post_json(url, body=b""):
    # Keep default TLS validation. Never forward credentials/images to redirected hosts.
    request = Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with build_opener(NoRedirect()).open(request, timeout=60) as response:
            raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ValueError("Response too large")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Unexpected response")
        return data
    except HTTPError as exc:
        # Never print the URL, raw response, or exception containing credentials.
        raise RuntimeError(f"百度 HTTP 错误 {exc.code}；没有自动重试") from None
    except (URLError, OSError, ValueError) as exc:
        raise RuntimeError("百度请求失败或返回异常；请检查网络、权限和额度（未自动重试）") from None


def prepare_upload(image, detect_edges=False, orient=False, cancel=None):
    validate_image(image)
    source = Image.fromarray(image)
    source.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    for _ in range(12):
        check_cancel(cancel)
        if min(source.size) < 15:
            raise ValueError("百度要求图片短边至少15像素")
        # Prefer lossless data; JPEG only when needed to satisfy the actual form limit.
        for fmt, quality in [("PNG", None), ("JPEG", 95), ("JPEG", 90), ("JPEG", 85), ("JPEG", 75)]:
            check_cancel(cancel)
            buf = BytesIO()
            if fmt == "PNG":
                source.save(buf, format=fmt)
            else:
                source.save(buf, format=fmt, quality=quality, subsampling=0)
            encoded = buf.getvalue()
            body = urlencode({"image": base64.b64encode(encoded).decode("ascii"),
                              "enable_detect": str(detect_edges).lower(),
                              "enable_ori": int(orient)}).encode("ascii")
            if len(body) <= MAX_BODY:
                with Image.open(BytesIO(encoded)) as uploaded:
                    pixels = np.array(uploaded.convert("RGB"))
                return body, pixels, {"upload_width": source.width, "upload_height": source.height,
                    "upload_format": fmt, "jpeg_quality": quality, "request_bytes": len(body)}
        source.thumbnail(tuple(max(1, int(n * 0.8)) for n in source.size), Image.Resampling.LANCZOS)
    raise ValueError("无法在百度大小限制内编码图片")


def decode_output(data):
    try:
        encoded = data["image_processed"]
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 40_000_000 or image.format not in ("PNG", "JPEG", "BMP", "WEBP"):
                raise ValueError("Invalid output")
            return np.array(image.convert("RGB"))
    except (KeyError, TypeError, ValueError, binascii.Error, OSError, Image.DecompressionBombError):
        raise RuntimeError("百度未返回可用的处理图片") from None


@dataclass
class BaiduEngine:
    api_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    detect_edges: bool = False
    orient: bool = False
    consent: bool = False
    name: str = field(default="baidu-v2", init=False)
    _token: str = field(default="", init=False, repr=False)

    def __post_init__(self):
        if not self.consent:
            raise ValueError("请确认允许将图片上传百度并可能产生费用")
        self.api_key = self.api_key.strip()
        self.secret_key = self.secret_key.strip()
        if not self.api_key or not self.secret_key:
            raise ValueError("请配置百度 OCR 应用 API Key 和 Secret Key")

    def metadata(self):
        # Explicit allowlist: credentials, token and raw responses are never exported.
        return {"engine": self.name, "provider": "baidu", "api_version": "v2",
                "enable_detect": self.detect_edges, "enable_ori": int(self.orient),
                "mask_available": False}

    def token(self):
        if not self._token:
            query = urlencode({"grant_type": "client_credentials", "client_id": self.api_key,
                               "client_secret": self.secret_key})
            data = post_json(TOKEN_URL + "?" + query)
            token = data.get("access_token")
            if not isinstance(token, str) or not token:
                raise RuntimeError("百度鉴权失败，请检查 OCR 应用凭证和权限")
            self._token = token
        return self._token

    def run(self, image):
        return self.run_with_progress(image, None)

    def run_with_progress(self, image, progress, cancel=None):
        check_cancel(cancel)
        if progress:
            progress("cloud_encode")
        body, uploaded, metrics = prepare_upload(image, self.detect_edges, self.orient, cancel)
        check_cancel(cancel)
        if progress:
            progress("cloud_auth")
        token = self.token()
        check_cancel(cancel)
        if progress:
            progress("cloud_request")
        check_cancel(cancel)
        started = time.perf_counter()
        data = post_json(API_URL + "?" + urlencode({"access_token": token}), body)
        seconds = time.perf_counter() - started
        check_cancel(cancel)
        if "error_code" in data:
            code = data["error_code"]
            code = str(code) if isinstance(code, int) or (isinstance(code, str) and code.isdigit() and len(code) <= 12) else "unknown"
            raise RuntimeError(f"百度 API 错误 {code}；请检查权限、额度及参数（未自动重试）")
        result = decode_output(data)
        log_id = data.get("log_id")
        log_id = str(log_id) if isinstance(log_id, int) or (isinstance(log_id, str) and log_id.isdigit() and len(log_id) <= 32) else None
        metrics.update({"device": "baidu-cloud", "api_seconds": round(seconds, 6),
                        "log_id": log_id, "output_width": result.shape[1], "output_height": result.shape[0],
                        "mask_available": False})
        return ErasureResult(result, None, metrics, {"api_input": uploaded})
