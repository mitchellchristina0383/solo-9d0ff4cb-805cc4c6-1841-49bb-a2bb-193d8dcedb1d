"""端到端自测：混合尺寸拼批、单图超额退回、到期派批、掩膜裁回原尺寸。

用法:  python selftest.py [base_url]      默认 http://127.0.0.1:8080
退出码 0 = 全部通过。
"""
from __future__ import annotations

import io
import sys
import time

import numpy as np
import requests
from PIL import Image

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = ""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(label)


def make_png(w: int, h: int, rect: tuple[int, int, int, int] | None = None,
             value: int = 200) -> bytes:
    """生成灰度 PNG；rect=(x,y,rw,rh) 为亮斑（缺陷），其余为背景 20。"""
    arr = np.full((h, w), 20, dtype=np.uint8)
    if rect:
        x, y, rw, rh = rect
        arr[y:y + rh, x:x + rw] = value
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def start_round(budget: int, wait_ms: int, threshold: int = 100):
    r = requests.post(f"{BASE}/api/round/start", json={
        "pixel_budget": budget, "max_wait_ms": wait_ms, "threshold": threshold})
    assert r.status_code == 200, f"start_round -> {r.status_code} {r.text}"


def stop_round():
    r = requests.post(f"{BASE}/api/round/stop")
    assert r.status_code == 200, f"stop_round -> {r.status_code} {r.text}"


def upload(files: list[tuple[str, bytes]]):
    r = requests.post(f"{BASE}/api/upload",
                      files=[("files", (n, b, "image/png")) for n, b in files])
    assert r.status_code == 200, f"upload -> {r.status_code} {r.text}"
    return r.json()["results"]


def status():
    return requests.get(f"{BASE}/api/status").json()


def item_by_name(st: dict, name: str) -> dict:
    return next(it for it in st["items"] if it["name"] == name)


def main():
    print(f"== 目标: {BASE}")

    print("-- 场景1: 混合尺寸 + 预算核算 + 单图超额退回")
    # 预算 300_000：A(512×512=262144) 独占一批；B(400×300)+C(100×100)
    # 补齐到 400×300 → 2×120000=240000 可同批；D(1000×400=400000) 单图超额退回。
    start_round(budget=300_000, wait_ms=10_000)
    res = upload([
        ("A_512x512.png", make_png(512, 512, rect=(10, 10, 50, 100))),   # 缺陷 5000 px
        ("B_400x300.png", make_png(400, 300, rect=(0, 0, 30, 20))),      # 缺陷 600 px
        ("C_100x100.png", make_png(100, 100, rect=(5, 5, 10, 10))),      # 缺陷 100 px
        ("D_1000x400.png", make_png(1000, 400, rect=(0, 0, 5, 5))),      # 超额
    ])
    acc = {r["name"]: r for r in res}
    check("A/B/C 接受入队", all(acc[n]["accepted"] for n in
          ("A_512x512.png", "B_400x300.png", "C_100x100.png")))
    check("D 单图超额被退回", not acc["D_1000x400.png"]["accepted"],
          acc["D_1000x400.png"].get("error", ""))
    stop_round()  # flush 尾批
    st = status()
    A, B, C, D = (item_by_name(st, n) for n in
                  ("A_512x512.png", "B_400x300.png", "C_100x100.png", "D_1000x400.png"))
    check("D 状态为 rejected", D["status"] == "rejected")
    check("A 独占批1 张量 1×512×512",
          A["batch_id"] == 1 and A["tensor_shape"] == [1, 512, 512], str(A))
    check("B/C 同批2 补齐张量 2×300×400(N×H×W)",
          B["batch_id"] == 2 and C["batch_id"] == 2
          and B["tensor_shape"] == [2, 300, 400] and C["tensor_shape"] == [2, 300, 400],
          f"B={B['tensor_shape']} C={C['tensor_shape']}")
    check("批1 触发原因=预算凑满", st["batches"][0]["reason"] == "budget_full")
    check("批2 触发原因=结束 flush", st["batches"][1]["reason"] == "flush")
    check("派批顺序符合等待先后(FIFO)", A["batch_id"] < B["batch_id"] == C["batch_id"])
    check("A 缺陷像素=5000（阈值分割正确）", A["defect_pixels"] == 5000, str(A["defect_pixels"]))
    check("B 缺陷像素=600（补齐区无伪缺陷）", B["defect_pixels"] == 600, str(B["defect_pixels"]))
    check("C 缺陷像素=100", C["defect_pixels"] == 100, str(C["defect_pixels"]))
    check("等待时间已记录且非负",
          all(it["wait_ms"] is not None and it["wait_ms"] >= 0 for it in (A, B, C)))
    # 掩膜裁回原尺寸
    for it, (w, h) in ((A, (512, 512)), (B, (400, 300)), (C, (100, 100))):
        r = requests.get(f"{BASE}/masks/{it['id']}.png")
        ok = r.status_code == 200 and Image.open(io.BytesIO(r.content)).size == (w, h)
        check(f"掩膜 {it['name']} 裁回 {w}×{h}", ok)
    # 场景1 结束后轮次已停，再上传应 409
    r = requests.post(f"{BASE}/api/upload",
                      files=[("files", ("x.png", make_png(8, 8), "image/png"))])
    check("轮次外上传被拒绝(409)", r.status_code == 409)

    print("-- 场景2: 到期派批（凑批超时）")
    start_round(budget=100_000_000, wait_ms=700)
    t0 = time.monotonic()
    upload([("E_200x150.png", make_png(200, 150, rect=(0, 0, 5, 5)))])  # 缺陷 25 px
    E = None
    while time.monotonic() - t0 < 5:
        st = status()
        E = item_by_name(st, "E_200x150.png")
        if E["status"] == "batched":
            break
        time.sleep(0.1)
    check("E 无需凑满即被派出", E is not None and E["status"] == "batched")
    if E and E["status"] == "batched":
        b = next(b for b in st["batches"] if b["batch_id"] == E["batch_id"])
        check("触发原因=凑批超时", b["reason"] == "timeout")
        check("等待时间≈最长凑批时间(≥650ms)", E["wait_ms"] >= 650,
              f"wait_ms={E['wait_ms']}")
        check("E 张量 1×150×200(N×H×W)", E["tensor_shape"] == [1, 150, 200])
        check("E 缺陷像素=25", E["defect_pixels"] == 25)
    stop_round()

    print("-- 场景3: 非法输入")
    start_round(budget=1000, wait_ms=200)
    r = requests.post(f"{BASE}/api/upload",
                      files=[("files", ("bad.png", b"not a png", "image/png"))])
    check("非 PNG 被退回", r.status_code == 200 and not r.json()["results"][0]["accepted"])
    rgb = io.BytesIO()
    Image.new("RGB", (10, 10)).save(rgb, format="PNG")
    r = requests.post(f"{BASE}/api/upload",
                      files=[("files", ("rgb.png", rgb.getvalue(), "image/png"))])
    check("RGB 图被退回（仅灰度）", not r.json()["results"][0]["accepted"])
    r = requests.post(f"{BASE}/api/round/start",
                      json={"pixel_budget": 1, "max_wait_ms": 200})
    check("重复开轮被拒绝(409)", r.status_code == 409)
    stop_round()

    print(f"\n== 结果: {'全部通过' if not FAILURES else f'{len(FAILURES)} 项失败: {FAILURES}'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
