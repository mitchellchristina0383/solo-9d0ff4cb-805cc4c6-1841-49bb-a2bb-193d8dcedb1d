"""端到端自测：拼批、退回、到期派批、掩膜裁回，以及分块补跑三条新链路。

覆盖：
- 场景1 混合尺寸拼批与预算核算、单图超额退回、FIFO 顺序、阈值计数、掩膜裁回；
- 场景2 到期派批（凑批超时，等待≈设定值）；
- 场景3 非法输入 / 重复开轮；
- 场景4 单图超限 -> 分块补跑成功：切块预算合规、并发发起仅一张、
  拼接掩膜与整图阈值分割逐像素一致、成功后开放原尺寸掩膜下载、重复/越权发起 409；
- 场景5 补跑期间普通图到期：普通批以 timeout 优先派出，批次顺序夹在分块推理之间；
- 场景6 补跑期间结束轮次：补跑中止并给出原因，不开放掩膜（404），新一轮可正常开启。

用法:  python selftest.py [base_url]      默认 http://127.0.0.1:8080
退出码 0 = 全部通过。

注：场景5 的交错顺序依赖补跑块间节流（docker-compose 设 CHUNK_STEP_MS=120，
app.py 默认 50ms）；若服务端把 CHUNK_STEP_MS 设为 0 且机器极快，补跑可能
在凑批时限前完成，此时场景5 的交错断言会失败——请按 README 用 Docker Compose
或默认环境变量启动被测服务。
"""
from __future__ import annotations

import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = ""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(label)


def make_array(w: int, h: int, rects: list[tuple[int, int, int, int]] | None = None,
               value: int = 200, bg: int = 20) -> np.ndarray:
    """生成灰度数组；rect=(x,y,rw,rh) 为亮斑（缺陷），其余为背景 bg。"""
    arr = np.full((h, w), bg, dtype=np.uint8)
    for x, y, rw, rh in rects or []:
        arr[y:y + rh, x:x + rw] = value
    return arr


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def make_png(w: int, h: int, rect: tuple[int, int, int, int] | None = None,
             value: int = 200) -> bytes:
    rects = [rect] if rect else None
    return png_bytes(make_array(w, h, rects, value=value))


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


def item_by_id(st: dict, image_id: int) -> dict:
    return next(it for it in st["items"] if it["id"] == image_id)


def start_rerun(image_id: int):
    return requests.post(f"{BASE}/api/rerun/{image_id}")


def wait_rerun_terminal(image_id: int, timeout: float = 30.0):
    """轮询直到某图补跑进入终态，返回 (status_snapshot, item)。"""
    t0 = time.monotonic()
    st = None
    it = None
    while time.monotonic() - t0 < timeout:
        st = status()
        it = item_by_id(st, image_id)
        rr = it.get("rerun")
        if rr and rr["status"] in ("succeeded", "failed", "aborted"):
            return st, it
        time.sleep(0.1)
    return st, it


def mask_array(image_id: int):
    r = requests.get(f"{BASE}/masks/{image_id}.png")
    if r.status_code != 200:
        return r.status_code, None, None
    img = Image.open(io.BytesIO(r.content))
    return r.status_code, img.size, (np.array(img) > 127).astype(np.uint8)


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

    print("-- 场景4: 单图超限 -> 分块补跑成功（预算合规/互斥/与整图分割一致/掩膜下载）")
    BUD4, WAIT4, THR4 = 50_000, 10_000, 100
    start_round(budget=BUD4, wait_ms=WAIT4, threshold=THR4)
    # R: 600×600=360000 超限；三个互不重叠亮斑，其中 (100,100,200,200) 跨越切块边界
    R_arr = make_array(600, 600, [(100, 100, 200, 200), (0, 0, 10, 10), (480, 480, 60, 60)],
                      value=220)
    R2_arr = make_array(300, 300, [(10, 10, 50, 50)], value=220)
    N_arr = make_array(50, 50, [(5, 5, 5, 5)], value=220)
    res4 = upload([
        ("R_600x600.png", png_bytes(R_arr)),
        ("R2_300x300.png", png_bytes(R2_arr)),
        ("N_50x50.png", png_bytes(N_arr)),
    ])
    acc4 = {r["name"]: r for r in res4}
    R_id = acc4["R_600x600.png"]["id"]
    R2_id = acc4["R2_300x300.png"]["id"]
    N_id = acc4["N_50x50.png"]["id"]
    check("R/R2 单图超限被退回",
          not acc4["R_600x600.png"]["accepted"] and not acc4["R2_300x300.png"]["accepted"],
          acc4["R_600x600.png"].get("error", ""))
    check("N 普通小图正常入队", acc4["N_50x50.png"]["accepted"])

    # 并发对两张退回图发起补跑：全局一次只补跑一张 -> 恰好一个 200、一个 409
    barrier = threading.Barrier(2)

    def concurrent_rerun(i):
        barrier.wait()
        resp = start_rerun(i)
        try:
            return resp.status_code, resp.json()
        except Exception:
            return resp.status_code, {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        out4 = list(pool.map(concurrent_rerun, (R_id, R2_id)))
    codes4 = sorted(c for c, _ in out4)
    check("并发发起补跑仅一张被接受(200/409)", codes4 == [200, 409], str(out4))
    busy_err = next((j.get("error", "") for c, j in out4 if c == 409), "")
    check("被拒方提示已有补跑进行中/一次只补跑一张", "一次只补跑一张" in busy_err, busy_err)
    winner_id = next(j["id"] for c, j in out4 if c == 200)
    loser_id = next(i for i in (R_id, R2_id) if i != winner_id)
    expected = {R_id: (R_arr, 600, 600, 9, 43700),
                R2_id: (R2_arr, 300, 300, 4, 2500)}
    w_arr, w_w, w_h, w_tiles, w_defects = expected[winner_id]

    st4, wit = wait_rerun_terminal(winner_id)
    wrr = wit["rerun"]
    check("获胜补跑终态=succeeded", wrr is not None and wrr["status"] == "succeeded",
          f"status={wrr and wrr['status']} msg={wrr and wrr['message']}")
    check(f"切块数量符合规划({w_tiles} 块)", wrr["total"] == w_tiles and wrr["done"] == w_tiles,
          f"total={wrr['total']} done={wrr['done']}")
    check("快照中全局补跑占用已释放", st4["rerun_active_id"] is None)

    chunk_batches = [b for b in st4["batches"]
                     if b["kind"] == "chunk" and b["chunk_image_id"] == winner_id]
    check("每块对应一条 chunk 推理记录", len(chunk_batches) == w_tiles,
          f"records={len(chunk_batches)}")
    check("每次块推理按补齐总像素核算且均<=本轮上限",
          all(b["tensor_shape"][0] == 1 and 0 < b["padded_pixels"] <= BUD4
              and b["padded_pixels"] == int(np.prod(b["tensor_shape"]))
              for b in chunk_batches),
          ", ".join(f"{b['tensor_shape']}={b['padded_pixels']}" for b in chunk_batches[:4]))
    boxes = wrr["chunks"]
    check("切块精确覆盖全图且互不重叠(面积和=原图)",
          sum(c["pixels"] for c in boxes) == w_w * w_h
          and all(c["status"] == "done" and c["batch_id"] is not None for c in boxes),
          f"area_sum={sum(c['pixels'] for c in boxes)}")
    check("块记录沿用本轮阈值(快照阈值一致)", st4["round"]["threshold"] == THR4)

    code, size, m01 = mask_array(winner_id)
    ref = (w_arr > THR4).astype(np.uint8)
    check("补跑掩膜 HTTP 200 且为原尺寸", code == 200 and size == (w_w, w_h), f"code={code} size={size}")
    check("拼接掩膜与整图阈值分割逐像素一致", m01 is not None and np.array_equal(m01, ref),
          f"差异像素={0 if m01 is None else int((m01 != ref).sum())}")
    check("补跑缺陷像素计数=整图阈值结果", wit["defect_pixels"] == w_defects
          and int(ref.sum()) == w_defects,
          f"item={wit['defect_pixels']} ref={int(ref.sum())} expect={w_defects}")

    r = requests.get(f"{BASE}/masks/{loser_id}.png")
    check("并发落败图未启动补跑、掩膜 404", r.status_code == 404, f"http={r.status_code}")

    # 胜者结束后，另一张退回图再补跑 -> 成功
    r = start_rerun(loser_id)
    check("首张完成后可对另一张发起补跑(200)", r.status_code == 200, f"{r.status_code} {r.text}")
    st4b, lit = wait_rerun_terminal(loser_id)
    lrr = lit["rerun"]
    l_arr, l_w, l_h, _, l_def = expected[loser_id]
    check("第二张补跑成功", lrr["status"] == "succeeded", str(lrr))
    code, size, lm01 = mask_array(loser_id)
    lref = (l_arr > THR4).astype(np.uint8)
    check("第二张拼接掩膜同样与整图一致且原尺寸",
          code == 200 and size == (l_w, l_h) and np.array_equal(lm01, lref),
          f"code={code} size={size} diff={0 if lm01 is None else int((lm01 != lref).sum())}")

    # 普通排队图 / 已成功图 再发起 -> 409
    r = start_rerun(N_id)
    check("普通（未退回）图发起补跑被拒(409)", r.status_code == 409, r.json().get("error", ""))
    r = start_rerun(winner_id)
    check("已成功图重复发起补跑被拒(409)", r.status_code == 409, r.json().get("error", ""))

    stop_round()  # flush 仍在排队的 N
    st4c = status()
    Nit = item_by_id(st4c, N_id)
    check("场景4 结束时普通尾批正常 flush 派出", Nit["status"] == "batched", str(Nit["status"]))
    r = start_rerun(R_id)
    check("轮次结束后发起补跑被拒(409)", r.status_code == 409)

    print("-- 场景5: 补跑期间普通图到期，下一次推理先派普通批")
    BUD5, WAIT5, THR5 = 80_000, 1200, 100
    start_round(budget=BUD5, wait_ms=WAIT5, threshold=THR5)
    N5_arr = make_array(250, 250, [(0, 0, 8, 8)], value=220)          # 64 缺陷 px，40000<=预算
    R5_arr = make_array(1600, 1600, [(100, 100, 300, 300), (1500, 1500, 40, 40)], value=220)
    res5 = upload([
        ("N5_250x250.png", png_bytes(N5_arr)),   # 先到：队首普通图
        ("R5_1600x1600.png", png_bytes(R5_arr)),  # 后到：单图 2.56M 超限退回
    ])
    a5 = {r["name"]: r for r in res5}
    N5_id = a5["N5_250x250.png"]["id"]
    R5_id = a5["R5_1600x1600.png"]["id"]
    check("N5 入队、R5 退回", a5["N5_250x250.png"]["accepted"]
          and not a5["R5_1600x1600.png"]["accepted"])

    r = start_rerun(R5_id)
    check("R5 分块补跑已发起(200)", r.status_code == 200, f"{r.status_code} {r.text}")

    # 等 N5 被到期派出；记录首次观察到派批瞬间 R5 是否仍在补跑
    t0 = time.monotonic()
    st5 = None
    n5_at_dispatch = None
    r5_running_at_n5 = False
    while time.monotonic() - t0 < 25:
        st5 = status()
        n5 = item_by_id(st5, N5_id)
        r5 = item_by_id(st5, R5_id)
        if n5["status"] == "batched":
            n5_at_dispatch = n5
            r5_running_at_n5 = bool(r5.get("rerun") and r5["rerun"]["status"] == "running")
            break
        time.sleep(0.05)
    check("普通队首图在凑批时限后被派出", n5_at_dispatch is not None,
          f"elapsed={time.monotonic()-t0:.1f}s")
    if n5_at_dispatch:
        nb = next(b for b in st5["batches"] if b["batch_id"] == n5_at_dispatch["batch_id"])
        check("普通批触发原因=凑批超时", nb["reason"] == "timeout" and nb["kind"] == "normal",
              str(nb))
        check("普通批等待≈设定凑批时间(≥1100ms)",
              n5_at_dispatch["wait_ms"] is not None and n5_at_dispatch["wait_ms"] >= 1100,
              f"wait_ms={n5_at_dispatch['wait_ms']}")
        check("普通批张量为 1×250×250（未被切块影响）",
              n5_at_dispatch["tensor_shape"] == [1, 250, 250],
              str(n5_at_dispatch["tensor_shape"]))
        check("观察到普通批派出时补跑仍在进行（确属交错而非补跑结束后）", r5_running_at_n5)

    # 等 R5 全部块成功，再用完整批次顺序核对「先派普通批、后续继续块推理」
    st5f, r5it = wait_rerun_terminal(R5_id, timeout=40)
    check("R5 补跑最终成功", r5it["rerun"]["status"] == "succeeded",
          str(r5it["rerun"].get("message")))
    batches5 = st5f["batches"]
    idx_n = next(i for i, b in enumerate(batches5) if b["batch_id"] == n5_at_dispatch["batch_id"])
    chunk_pos = [i for i, b in enumerate(batches5)
                 if b["kind"] == "chunk" and b["chunk_image_id"] == R5_id]
    check("R5 共 36 个块推理记录(1600²/80000 网格)", len(chunk_pos) == 36,
          f"chunks={len(chunk_pos)}")
    check("到期普通批之前已有分块推理、之后仍有分块推理（交错不饿死普通图）",
          bool(chunk_pos) and min(chunk_pos) < idx_n < max(chunk_pos),
          f"idxN={idx_n} chunkRange={min(chunk_pos)}..{max(chunk_pos)}")
    after = batches5[idx_n + 1] if idx_n + 1 < len(batches5) else None
    check("普通批之后的下一次推理即 R5 的后续分块（让路点顺序）",
          after is not None and after["kind"] == "chunk" and after["chunk_image_id"] == R5_id,
          f"next={after and (after['kind'], after['chunk_image_id'], after['chunk_index'])}")
    code, size, m5 = mask_array(R5_id)
    ref5 = (R5_arr > THR5).astype(np.uint8)
    check("场景5 R5 拼接掩膜与整图分割一致且原尺寸 1600×1600",
          code == 200 and size == (1600, 1600) and np.array_equal(m5, ref5),
          f"code={code} size={size} diff={0 if m5 is None else int((m5 != ref5).sum())}")
    stop_round()

    print("-- 场景6: 补跑期间结束轮次 -> 中止补跑、说明原因、不开放掩膜")
    BUD6, WAIT6 = 20_000, 10_000
    start_round(budget=BUD6, wait_ms=WAIT6, threshold=100)
    A6_arr = make_array(1000, 1000, [(50, 50, 100, 100)], value=220)
    res6 = upload([("A6_1000x1000.png", png_bytes(A6_arr))])
    A6_id = res6[0]["id"]
    check("A6 单图超限被退回", not res6[0]["accepted"], res6[0].get("error", ""))
    r = start_rerun(A6_id)
    check("A6 补跑已发起(200，规划 64 块)", r.status_code == 200
          and r.json().get("chunk_total") == 64, f"{r.status_code} {r.text}")

    t0 = time.monotonic()
    st6 = None
    a6 = None
    while time.monotonic() - t0 < 10:
        st6 = status()
        a6 = item_by_id(st6, A6_id)
        if a6["rerun"] and a6["rerun"]["done"] >= 3:
            break
        time.sleep(0.05)
    check("中止前已有若干块完成（补跑确实在进行）",
          a6 is not None and a6["rerun"]["done"] >= 3,
          f"done={a6 and a6['rerun']['done']}")

    r = requests.post(f"{BASE}/api/round/stop")
    check("结束轮次接口 200（尾批 flush、补跑线程被等待落定）", r.status_code == 200,
          f"{r.status_code} {r.text[:200]}")

    final6 = None
    for _ in range(100):
        st6 = status()
        a6 = item_by_id(st6, A6_id)
        if a6["rerun"]["status"] in ("aborted", "failed"):
            final6 = a6
            break
        time.sleep(0.1)
    check("补跑终态=aborted", final6 is not None and final6["rerun"]["status"] == "aborted",
          f"rerun={final6 and final6['rerun']}")
    check("页面/快照给出中止原因（轮次结束）",
          final6 is not None and "轮次" in (final6["rerun"]["message"] or ""),
          final6 and final6["rerun"]["message"])
    check("中止后未挂出掩膜(has_mask=False)", final6 is not None and final6["has_mask"] is False)
    r = requests.get(f"{BASE}/masks/{A6_id}.png")
    check("原尺寸掩膜下载不开放(404)", r.status_code == 404, f"http={r.status_code}")
    st6 = status()
    check("轮次状态=未进行", st6["round"]["active"] is False and st6["rerun_active_id"] is None)
    check("已完成的块记录仍留痕且均未拼出掩膜",
          any(b["kind"] == "chunk" and b["chunk_image_id"] == A6_id for b in st6["batches"]))

    # 中止后开新一轮：编号重置、状态清空，旧补跑线程不得污染新轮
    start_round(budget=1000, wait_ms=200)
    r = upload([("NEW_8x8.png", make_png(8, 8, rect=(1, 1, 2, 2)))])
    check("中止后可正常开新一轮并上传", r[0]["accepted"] and r[0]["id"] == 1, str(r[0]))
    stop_round()

    print(f"\n== 结果: {'全部通过' if not FAILURES else f'{len(FAILURES)} 项失败: {FAILURES}'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
