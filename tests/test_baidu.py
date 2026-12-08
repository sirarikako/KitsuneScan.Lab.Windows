import base64
from io import BytesIO
import json
import threading
from urllib.parse import parse_qs, urlsplit
import zipfile

import numpy as np
import pytest
from PIL import Image

from lab import baidu
from lab.cancellation import ProcessingCancelled
from lab.experiment import run_batch, preview


def encoded_image(size=(30, 25)):
    buf = BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_opt_in_and_credentials():
    with pytest.raises(ValueError, match="上传"):
        baidu.BaiduEngine("key", "secret")
    with pytest.raises(ValueError, match="配置"):
        baidu.BaiduEngine("", "", consent=True)


def test_upload_encoding_limit_and_resolution(monkeypatch):
    image = np.random.default_rng(9).integers(0, 256, (100, 180, 3), dtype=np.uint8)
    monkeypatch.setattr(baidu, "MAX_BODY", 12000)
    body, pixels, meta = baidu.prepare_upload(image)
    assert len(body) <= 12000
    form = parse_qs(body.decode("ascii"))
    assert form["enable_detect"] == ["false"] and form["enable_ori"] == ["0"]
    with Image.open(BytesIO(base64.b64decode(form["image"][0]))) as uploaded:
        assert np.array_equal(np.array(uploaded.convert("RGB")), pixels)
    assert meta["request_bytes"] == len(body)
    assert meta["upload_width"] == pixels.shape[1]
    assert meta["upload_height"] == pixels.shape[0]
    body, pixels, meta = baidu.prepare_upload(np.full((30, 5000, 3), 255, np.uint8))
    assert pixels.shape[1] == 4096
    with pytest.raises(ValueError, match="15"):
        baidu.prepare_upload(np.zeros((14, 25, 3), np.uint8))


def test_cloud_batch_native_dimensions_and_no_secret_export(tmp_path, monkeypatch):
    calls = []
    def mock(url, body=b""):
        calls.append((url, body))
        if url.startswith(baidu.TOKEN_URL):
            query = parse_qs(urlsplit(url).query)
            assert query["client_id"] == ["PRIVATE_KEY_123"]
            assert query["client_secret"] == ["PRIVATE_SECRET_456"]
            return {"access_token": "PRIVATE_TOKEN_789"}
        assert url.startswith(baidu.API_URL)
        assert parse_qs(urlsplit(url).query)["access_token"] == ["PRIVATE_TOKEN_789"]
        form = parse_qs(body.decode("ascii"))
        assert form["enable_detect"] == ["true"]
        assert form["enable_ori"] == ["1"]
        return {"image_processed": encoded_image(), "log_id": 123456}
    monkeypatch.setattr(baidu, "post_json", mock)
    source = tmp_path / "sample.png"
    Image.new("RGB", (40, 35), "gray").save(source)
    before = source.read_bytes()
    engine = baidu.BaiduEngine("PRIVATE_KEY_123", "PRIVATE_SECRET_456", True, True, True)
    folder, rows, archive = run_batch([source, source], engine, tmp_path / "results")
    assert len(calls) == 3
    assert all(r["status"] == "ok" for r in rows), rows
    assert all(r["mask_pixels"] is None and r["changed_pixels"] is None for r in rows)
    assert rows[0]["output_width"] == 30 and rows[0]["output_height"] == 25
    page = folder / "page-001"
    assert not (page / "mask.png").exists()
    assert not (page / "changed.png").exists()
    original, result, diagnostic = preview(page, 50, 50, 1, "api_input")
    assert original.size == diagnostic.size == (40, 35)
    assert result.size == (30, 25)
    assert preview(page, 50, 50, 1, "mask")[2] is None
    assert source.read_bytes() == before
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name.endswith(".json"):
                data = z.read(name)
                assert b"PRIVATE_KEY_123" not in data
                assert b"PRIVATE_SECRET_456" not in data
                assert b"PRIVATE_TOKEN_789" not in data
    assert "PRIVATE" not in repr(engine)


def test_api_error_no_retry(monkeypatch):
    calls = []
    def mock(url, body=b""):
        calls.append(url)
        if url.startswith(baidu.TOKEN_URL):
            return {"access_token": "token"}
        return {"error_code": 17, "error_msg": "secret must not be shown"}
    monkeypatch.setattr(baidu, "post_json", mock)
    engine = baidu.BaiduEngine("key", "secret", consent=True)
    with pytest.raises(RuntimeError, match="API 错误 17") as exc:
        engine.run(np.zeros((20, 20, 3), np.uint8))
    assert "secret" not in str(exc.value)
    assert len(calls) == 2


def test_cancel_before_upload(monkeypatch):
    cancel = threading.Event()
    calls = []
    def mock(url, body=b""):
        calls.append(url)
        cancel.set()
        return {"access_token": "token"}
    monkeypatch.setattr(baidu, "post_json", mock)
    engine = baidu.BaiduEngine("key", "secret", consent=True)
    with pytest.raises(ProcessingCancelled):
        engine.run_with_progress(np.zeros((20, 20, 3), np.uint8), None, cancel=cancel)
    assert len(calls) == 1 and calls[0].startswith(baidu.TOKEN_URL)


def test_preview_never_calls_cloud(monkeypatch, tmp_path):
    from app import preview_stages, visible_settings, cloud_visibility
    def forbid(*args, **kwargs):
        raise AssertionError("Preview must not call the network")
    monkeypatch.setattr(baidu, "post_json", forbid)
    path = tmp_path / "sample.png"
    Image.new("RGB", (30, 30), "white").save(path)
    assert preview_stages([str(path)], 0, "baidu-v2", True, ["red"], 50, 0,
                          "combined", ["adaptive"], 101, 10, 0.2) == (None, None, [], "")
    assert all(not item["visible"] for item in visible_settings("baidu-v2", True, "auto", ["adaptive"]))
    assert cloud_visibility("baidu-v2")["visible"]
    assert not cloud_visibility("strnet2")["visible"]
