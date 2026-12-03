"""Flask 试跑页：缺陷分割拼批台。

两台线扫相机共用一台缺陷分割机。开一轮时设定每批像素上限与最长凑批时间，
随后陆续上传灰度 PNG；页面实时显示每张图的批号、实际张量尺寸和等待时间。
"""
from __future__ import annotations

import io
import os

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from batching import (
    Batcher,
    RoundAlreadyActive,
    RoundConfig,
    RoundNotActive,
)

app = Flask(__name__)
batcher = Batcher()


def load_gray_png(raw: bytes) -> np.ndarray:
    """解析灰度 PNG 为 (H, W) uint8。支持 8 位 L 与 16 位 I;16（降为 8 位）。"""
    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.format != "PNG":
        raise ValueError(f"仅接受 PNG 文件（实际 {img.format}）")
    if img.mode == "L":
        return np.array(img, dtype=np.uint8)
    if img.mode in ("I;16", "I;16B", "I"):
        return (np.array(img, dtype=np.uint16) // 257).astype(np.uint8)
    raise ValueError(f"仅接受灰度 PNG（当前模式 {img.mode}）")


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/round/start")
def round_start():
    data = request.get_json(silent=True) or request.form
    try:
        cfg = RoundConfig(
            pixel_budget=int(data["pixel_budget"]),
            max_wait_ms=int(data["max_wait_ms"]),
            threshold=int(data.get("threshold", 128)),
        )
        batcher.start_round(cfg)
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"ok": False, "error": f"参数无效: {e}"}), 400
    except RoundAlreadyActive as e:
        return jsonify({"ok": False, "error": str(e)}), 409
    return jsonify({"ok": True})


@app.post("/api/round/stop")
def round_stop():
    try:
        batcher.stop_round()
    except RoundNotActive as e:
        return jsonify({"ok": False, "error": str(e)}), 409
    return jsonify({"ok": True})


@app.post("/api/reset")
def reset():
    try:
        batcher.reset()
    except RoundAlreadyActive as e:
        return jsonify({"ok": False, "error": str(e)}), 409
    return jsonify({"ok": True})


@app.post("/api/upload")
def upload():
    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"ok": False, "error": "未收到文件"}), 400
    results = []
    for f in files:
        name = f.filename or "unnamed.png"
        try:
            array = load_gray_png(f.read())
        except Exception as e:  # 非 PNG / 非灰度：本次请求内退回，不进队列
            results.append({"name": name, "accepted": False, "error": str(e)})
            continue
        try:
            item = batcher.submit(name, array)
        except RoundNotActive as e:
            return jsonify({"ok": False, "error": str(e), "results": results}), 409
        results.append(
            {
                "name": name,
                "accepted": item.status != "rejected",
                "id": item.image_id,
                "status": item.status,
                "error": item.reject_reason,
            }
        )
    return jsonify({"ok": True, "results": results})


@app.get("/api/status")
def status():
    return jsonify(batcher.snapshot())


@app.get("/masks/<int:image_id>.png")
def mask_png(image_id: int):
    mask = batcher.get_mask(image_id)
    if mask is None:
        abort(404)
    img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, threaded=True)
