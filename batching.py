"""尺寸感知拼批核心。

两台线扫相机共用一台缺陷分割机。本模块负责：
- 开一轮时记录每批像素上限 / 最长凑批时间 / 分割阈值；
- 陆续到达的灰度图按到达先后（FIFO）排队凑批；
- 批内图补齐到共同的最大宽高，按补齐后的总像素（N × maxH × maxW）核算预算；
- 单图自身像素即超预算 -> 直接退回；
- 当前批再加一张会超预算 -> 先派当前批，新图开新批；
- 队首等待超过最长凑批时间 -> 看门狗强制派批；
- 派批时用 NumPy 对整批张量做一次向量化阈值分割，掩膜逐张裁回原尺寸；
- 对单图超限被退回的图提供「分块补跑」：切成每块面积 <= 预算的矩形网格，
  一次只补跑一张（全局同一时刻只有一个补跑任务），逐块沿用本轮阈值与
  ``segment_batch`` 推理（每块 batch=1，按补齐后总像素=块面积核算，不超上限）；
  各块成功后按原坐标拼接，点阈值分割逐像素等价于整图分割；任一块失败或
  轮次结束即中止，不写入/开放原尺寸掩膜。补跑每块推理前先让到期的普通批
  优先派出，保证普通图凑批时限不被补跑挤占。
"""
from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np


class RoundNotActive(RuntimeError):
    """当前没有进行中的轮次。"""


class RoundAlreadyActive(RuntimeError):
    """已有进行中的轮次。"""


class RerunConflict(RuntimeError):
    """分块补跑状态冲突：图不可补跑、已有补跑在跑或补跑已结束。"""


@dataclass
class RoundConfig:
    pixel_budget: int        # 每批补齐后的总像素上限
    max_wait_ms: int         # 最长凑批时间（队首等待超过即派批）
    threshold: int = 128     # 灰度分割阈值 (0-255)


@dataclass
class ChunkInfo:
    """分块补跑中的一个矩形块（原图像素坐标，左闭右开）。"""

    index: int
    y0: int
    y1: int
    x0: int
    x1: int
    status: str = "pending"          # pending / done / failed
    batch_id: int | None = None     # 该块一次推理对应的批次记录号
    defect_pixels: int | None = None

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def pixels(self) -> int:
        return self.height * self.width


@dataclass
class ImageItem:
    image_id: int
    name: str
    array: np.ndarray                # (H, W) uint8 原图
    arrival: float                   # time.monotonic() 到达时刻
    status: str = "queued"           # queued / batched / rejected / chunked
    batch_id: int | None = None
    tensor_shape: tuple | None = None  # (N, maxH, maxW)
    wait_ms: float | None = None     # 到达 -> 派批
    defect_pixels: int | None = None
    reject_reason: str | None = None
    mask: np.ndarray | None = None   # 裁回原尺寸的 0/1 掩膜（补跑成功后为拼接全图）
    # ---- 分块补跑状态 ----
    rerun_status: str | None = None  # None=未发起 / running / succeeded / failed / aborted
    rerun_message: str | None = None
    chunk_total: int = 0
    chunk_done: int = 0
    chunks: list[ChunkInfo] = field(default_factory=list)
    rerun_started_at: float | None = None
    rerun_finished_at: float | None = None

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


@dataclass
class BatchRecord:
    batch_id: int
    reason: str                      # budget_full / timeout / flush / chunk
    tensor_shape: tuple              # (N, maxH, maxW)
    image_ids: list
    dispatched_at: float             # time.time() 墙钟，用于页面显示
    kind: str = "normal"             # normal=普通拼批；chunk=分块补跑的单块推理
    chunk_image_id: int | None = None
    chunk_index: int | None = None
    tile_box: tuple | None = None    # (y0, y1, x0, x1)


def padded_cost(arrays: list[np.ndarray]) -> int:
    """补齐到共同最大宽高后的总像素：N × maxH × maxW。"""
    max_h = max(a.shape[0] for a in arrays)
    max_w = max(a.shape[1] for a in arrays)
    return len(arrays) * max_h * max_w


def segment_batch(arrays: list[np.ndarray], threshold: int):
    """整批阈值分割。

    返回 (tensor_shape, masks)：masks 已逐张裁回各图原尺寸。
    补齐区域填 0，阈值 > 0 时不会引入伪缺陷。
    """
    n = len(arrays)
    max_h = max(a.shape[0] for a in arrays)
    max_w = max(a.shape[1] for a in arrays)
    tensor = np.zeros((n, max_h, max_w), dtype=np.uint8)
    for i, a in enumerate(arrays):
        tensor[i, : a.shape[0], : a.shape[1]] = a
    masks = (tensor > threshold).astype(np.uint8)  # 整批一次向量化
    cropped = [masks[i, : a.shape[0], : a.shape[1]].copy() for i, a in enumerate(arrays)]
    return (n, max_h, max_w), cropped


def plan_tiles(h: int, w: int, budget: int) -> list[tuple[int, int, int, int]]:
    """把 H×W 超限图切成矩形网格块，保证每块自身像素 <= budget。

    切块基准边长取 ``floor(sqrt(budget))``：块宽 ``tw = min(W, s)``，
    块高 ``th = budget // tw``，于是满块 ``th*tw <= budget``；
    沿高、宽按步长切网格，边角块是余量、尺寸只更小。返回行优先的
    ``(y0, y1, x0, x1)`` 列表（左闭右开，覆盖整图、互不重叠）。

    阈值分割是逐像素运算，这种精确裁剪 + 分别分割 + 原位拼接的结果
    与对整图做一次 ``array > threshold`` 完全一致。
    """
    if budget < 1:
        raise ValueError("pixel_budget 必须 >= 1")
    if h < 1 or w < 1:
        raise ValueError("图像尺寸必须为正")
    side = math.isqrt(budget)
    tw = max(1, min(w, side))
    th = max(1, budget // tw)
    boxes: list[tuple[int, int, int, int]] = []
    y = 0
    while y < h:
        y1 = min(h, y + th)
        x = 0
        while x < w:
            x1 = min(w, x + tw)
            boxes.append((y, y1, x, x1))
            x = x1
        y = y1
    # 不变量自检（规划错误应尽早暴露，而不是把超预算块送进推理）
    for y0, y1, x0, x1 in boxes:
        if (y1 - y0) * (x1 - x0) > budget:
            raise RuntimeError("分块规划产生超预算块")
    return boxes


class Batcher:
    """线程安全的拼批器。Flask 层与自测共用同一套逻辑。"""

    def __init__(self, watchdog_interval_s: float = 0.05,
                 chunk_step_delay_s: float = 0.0):
        self._lock = threading.RLock()
        self._cfg: RoundConfig | None = None
        self._active = False
        self._open: list[ImageItem] = []          # 正在凑的批（FIFO）
        self._image_ids = itertools.count(1)
        self._batch_ids = itertools.count(1)
        self.items: dict[int, ImageItem] = {}
        self.batches: list[BatchRecord] = []
        self._watchdog_interval = watchdog_interval_s
        self._chunk_step_delay = max(0.0, chunk_step_delay_s)  # 块间节流，给普通批让路
        self._stop_evt = threading.Event()
        self._watchdog: threading.Thread | None = None
        # 分块补跑：全局同一时刻只允许一张图在补跑
        self._rerun_thread: threading.Thread | None = None
        self._rerun_active_id: int | None = None
        self._generation = 0                      # 轮次代号，防止旧轮线程污染新轮状态

    # ---------------- 轮次控制 ----------------

    def start_round(self, cfg: RoundConfig) -> None:
        if cfg.pixel_budget < 1:
            raise ValueError("pixel_budget 必须 >= 1")
        if cfg.max_wait_ms < 50:
            raise ValueError("max_wait_ms 必须 >= 50")
        if not 0 <= cfg.threshold <= 255:
            raise ValueError("threshold 必须在 0..255")
        with self._lock:
            if self._active:
                raise RoundAlreadyActive("已有进行中的轮次，请先结束")
            # 新一轮清空上次试跑结果，编号重新从 1 开始
            self.items.clear()
            self.batches.clear()
            self._open = []
            self._image_ids = itertools.count(1)
            self._batch_ids = itertools.count(1)
            self._rerun_thread = None
            self._rerun_active_id = None
            self._generation += 1
            self._cfg = cfg
            self._active = True
            self._stop_evt.clear()
            self._watchdog = threading.Thread(target=self._watchdog_loop, daemon=True)
            self._watchdog.start()

    def stop_round(self) -> None:
        """结束轮次：把尚未凑满的尾批立即派出（flush）；补跑任务随之中止。"""
        with self._lock:
            if not self._active:
                raise RoundNotActive("当前没有进行中的轮次")
            if self._open:
                self._dispatch_locked(self._open, reason="flush")
                self._open = []
            self._active = False
            self._stop_evt.set()
            rerun_thread = self._rerun_thread
        if self._watchdog:
            self._watchdog.join(timeout=2)
            self._watchdog = None
        # 等补跑线程观察到轮次结束并落定 aborted 状态，避免与下一轮编号复用竞争
        if rerun_thread is not None:
            rerun_thread.join(timeout=5)
        with self._lock:
            if (
                rerun_thread is not None
                and self._rerun_thread is rerun_thread
                and not rerun_thread.is_alive()
            ):
                self._rerun_thread = None
                self._rerun_active_id = None

    def reset(self) -> None:
        with self._lock:
            if self._active:
                raise RoundAlreadyActive("轮次进行中，无法清空")
            self.items.clear()
            self.batches.clear()
            self._open = []
            self._cfg = None
            self._rerun_thread = None
            self._rerun_active_id = None
            self._generation += 1

    # ---------------- 提交与派批 ----------------

    def submit(self, name: str, array: np.ndarray) -> ImageItem:
        """登记一张图。单图超额直接退回；否则按 FIFO 凑批，必要时先派旧批。"""
        with self._lock:
            if not self._active:
                raise RoundNotActive("请先开一轮再上传")
            item = ImageItem(
                image_id=next(self._image_ids),
                name=name,
                array=array,
                arrival=time.monotonic(),
            )
            self.items[item.image_id] = item
            own = array.shape[0] * array.shape[1]
            if own > self._cfg.pixel_budget:
                item.status = "rejected"
                item.reject_reason = (
                    f"单图 {own} 像素超过每批上限 {self._cfg.pixel_budget}，已退回"
                )
                return item
            candidate = self._open + [item]
            if padded_cost([it.array for it in candidate]) <= self._cfg.pixel_budget:
                self._open = candidate
            else:
                # 当前批已满：按等待先后先派旧批，新图开新批
                self._dispatch_locked(self._open, reason="budget_full")
                self._open = [item]
            return item

    def _dispatch_locked(self, items: list[ImageItem], reason: str) -> None:
        """派批（须持锁）：整批分割、裁掩膜、登记等待时间。"""
        if not items:
            return
        batch_id = next(self._batch_ids)
        shape, masks = segment_batch([it.array for it in items], self._cfg.threshold)
        now = time.monotonic()
        for it, mask in zip(items, masks):
            it.status = "batched"
            it.batch_id = batch_id
            it.tensor_shape = shape
            it.wait_ms = round((now - it.arrival) * 1000, 1)
            it.mask = mask
            it.defect_pixels = int(mask.sum())
        self.batches.append(
            BatchRecord(
                batch_id=batch_id,
                reason=reason,
                tensor_shape=shape,
                image_ids=[it.image_id for it in items],
                dispatched_at=time.time(),
            )
        )

    def _watchdog_loop(self) -> None:
        """队首等待超过最长凑批时间即强制派批（FIFO，等最久的优先）。"""
        while not self._stop_evt.wait(self._watchdog_interval):
            with self._lock:
                if not self._active or not self._open:
                    continue
                waited_ms = (time.monotonic() - self._open[0].arrival) * 1000
                if waited_ms >= self._cfg.max_wait_ms:
                    self._dispatch_locked(self._open, reason="timeout")
                    self._open = []

    # ---------------- 分块补跑（单张、串行、预算不变） ----------------

    def start_chunk_rerun(self, image_id: int) -> ImageItem:
        """为一张单图超限被退回的图发起分块补跑。

        全局同一时刻只允许一个补跑任务；任务在后台线程逐块推理。
        """
        with self._lock:
            if not self._active or self._cfg is None:
                raise RoundNotActive("请先开一轮再发起分块补跑")
            it = self.items.get(image_id)
            if it is None:
                raise KeyError(image_id)
            if it.rerun_status == "running" or self._rerun_active_id is not None:
                raise RerunConflict(
                    f"已有分块补跑进行中（图片 #{self._rerun_active_id}），一次只补跑一张")
            if it.rerun_status == "succeeded":
                raise RerunConflict(f"图片 #{image_id} 已分块补跑成功，掩膜已开放下载")
            if it.rerun_status in ("failed", "aborted"):
                raise RerunConflict(
                    f"图片 #{image_id} 的分块补跑已{('失败' if it.rerun_status == 'failed' else '中止')}"
                    f"（{it.rerun_message or ''}），本轮不再重试，请开新一轮后重新上传")
            if it.status != "rejected" or not it.reject_reason:
                raise RerunConflict(f"图片 #{image_id} 不是因像素超限被退回的图，无需分块补跑")
            boxes = plan_tiles(it.height, it.width, self._cfg.pixel_budget)
            it.chunks = [
                ChunkInfo(index=i, y0=y0, y1=y1, x0=x0, x1=x1)
                for i, (y0, y1, x0, x1) in enumerate(boxes)
            ]
            it.chunk_total = len(it.chunks)
            it.chunk_done = 0
            it.rerun_status = "running"
            it.rerun_message = None
            it.rerun_started_at = time.monotonic()
            it.rerun_finished_at = None
            self._rerun_active_id = image_id
            gen = self._generation
            thread = threading.Thread(
                target=self._rerun_worker,
                args=(image_id, gen),
                name=f"chunk-rerun-{image_id}",
                daemon=True,
            )
            self._rerun_thread = thread
            thread.start()
            return it

    def _rerun_worker(self, image_id: int, generation: int) -> None:
        try:
            self._run_chunk_rerun(image_id, generation)
        except Exception as e:  # 任一块推理异常 -> 整个补跑中止，不开放掩膜
            self._finish_rerun_failed(image_id, generation,
                                      f"分块推理失败，已停止补跑：{type(e).__name__}: {e}")

    def _dispatch_due_normal_locked(self) -> None:
        """补跑每块推理前的让路点：队首普通图到凑批时限则先派普通批。

        看门狗每 50ms 也会做同样检查；这里在补跑节拍上再检查一次，
        保证「下一次推理」前到期的普通批一定先派出（锁内顺序即派批顺序）。
        """
        if self._open and self._cfg is not None:
            waited_ms = (time.monotonic() - self._open[0].arrival) * 1000
            if waited_ms >= self._cfg.max_wait_ms:
                self._dispatch_locked(self._open, reason="timeout")
                self._open = []

    def _run_chunk_rerun(self, image_id: int, generation: int) -> None:
        with self._lock:
            it = self.items.get(image_id)
            if it is None:
                return
            h, w = it.height, it.width
            stitched = np.zeros((h, w), dtype=np.uint8)  # 逐块原位拼接，成功前不挂到 item.mask

        for chunk in it.chunks:
            with self._lock:
                # 轮次结束 / 轮次换代 / 状态被置停：立即中止，不开放掩膜
                cur = self.items.get(image_id)
                if cur is None or generation != self._generation:
                    return
                if not self._active:
                    self._finish_rerun_aborted_locked(
                        image_id, "轮次已结束，分块补跑停止；各块未全部成功，不开放掩膜下载")
                    return
                if cur.rerun_status != "running":
                    self._finish_rerun_aborted_locked(
                        image_id, cur.rerun_message or "分块补跑已被中止，不开放掩膜下载")
                    return
                it = cur

                # 1) 先让到期的普通批派出（本次推理先派普通批）
                self._dispatch_due_normal_locked()

                # 2) 本块一次推理：batch=1，补齐后总像素=块面积，规划保证 <= 预算
                tile = it.array[chunk.y0:chunk.y1, chunk.x0:chunk.x1]
                cost = padded_cost([tile])
                if cost > self._cfg.pixel_budget:
                    raise RuntimeError(
                        f"块 {chunk.index} 补齐像素 {cost} 超过本轮上限 "
                        f"{self._cfg.pixel_budget}")
                shape, masks = segment_batch([tile], self._cfg.threshold)
                mask = masks[0]  # 与块同尺寸的 0/1 掩膜

                batch_id = next(self._batch_ids)
                self.batches.append(BatchRecord(
                    batch_id=batch_id,
                    reason="chunk",
                    tensor_shape=shape,
                    image_ids=[image_id],
                    dispatched_at=time.time(),
                    kind="chunk",
                    chunk_image_id=image_id,
                    chunk_index=chunk.index,
                    tile_box=(chunk.y0, chunk.y1, chunk.x0, chunk.x1),
                ))
                chunk.batch_id = batch_id
                chunk.defect_pixels = int(mask.sum())
                chunk.status = "done"
                stitched[chunk.y0:chunk.y1, chunk.x0:chunk.x1] = mask
                it.chunk_done += 1

            # 块间节流（默认 0；部署可用 CHUNK_STEP_MS 调大以便观察/让路）
            if self._chunk_step_delay > 0:
                time.sleep(self._chunk_step_delay)

        # 3) 各块全部成功：拼接掩膜与整图阈值分割逐像素一致，此时才开放下载
        with self._lock:
            cur = self.items.get(image_id)
            if cur is None or generation != self._generation:
                return
            if not self._active or cur.rerun_status != "running":
                self._finish_rerun_aborted_locked(
                    image_id, "收尾前轮次已结束，分块补跑停止；不开放掩膜下载")
                return
            cur.mask = stitched
            cur.defect_pixels = int(stitched.sum())
            cur.status = "chunked"
            cur.rerun_status = "succeeded"
            cur.rerun_message = None
            cur.rerun_finished_at = time.monotonic()
            if self._rerun_active_id == image_id:
                self._rerun_active_id = None
            if self._rerun_thread is threading.current_thread():
                self._rerun_thread = None

    def _finish_rerun_aborted_locked(self, image_id: int, message: str) -> None:
        """调用方须持锁。轮次结束等中止路径：保留原因，绝不设置 mask。"""
        it = self.items.get(image_id)
        if it is not None and it.rerun_status == "running":
            it.rerun_status = "aborted"
            it.rerun_message = message
            it.rerun_finished_at = time.monotonic()
        if self._rerun_active_id == image_id:
            self._rerun_active_id = None
        if self._rerun_thread is threading.current_thread():
            self._rerun_thread = None

    def _finish_rerun_failed(self, image_id: int, generation: int, message: str) -> None:
        with self._lock:
            if generation != self._generation:
                return
            it = self.items.get(image_id)
            if it is not None and it.rerun_status == "running":
                it.rerun_status = "failed"
                it.rerun_message = message
                it.rerun_finished_at = time.monotonic()
            if self._rerun_active_id == image_id:
                self._rerun_active_id = None
            if self._rerun_thread is threading.current_thread():
                self._rerun_thread = None

    # ---------------- 状态快照 ----------------

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            items = []
            for it in sorted(self.items.values(), key=lambda x: x.image_id):
                rerun = None
                if it.rerun_status is not None:
                    rerun = {
                        "status": it.rerun_status,
                        "message": it.rerun_message,
                        "total": it.chunk_total,
                        "done": it.chunk_done,
                        "started_at": it.rerun_started_at,
                        "finished_at": it.rerun_finished_at,
                        "chunks": [
                            {
                                "index": c.index,
                                "box": [c.y0, c.y1, c.x0, c.x1],
                                "height": c.height,
                                "width": c.width,
                                "pixels": c.pixels,
                                "status": c.status,
                                "batch_id": c.batch_id,
                                "defect_pixels": c.defect_pixels,
                            }
                            for c in it.chunks
                        ],
                    }
                items.append(
                    {
                        "id": it.image_id,
                        "name": it.name,
                        "width": it.width,
                        "height": it.height,
                        "pixels": it.width * it.height,
                        "status": it.status,
                        "batch_id": it.batch_id,
                        "tensor_shape": list(it.tensor_shape) if it.tensor_shape else None,
                        "wait_ms": it.wait_ms,
                        "waiting_ms": round((now - it.arrival) * 1000, 1)
                        if it.status == "queued"
                        else None,
                        "defect_pixels": it.defect_pixels,
                        "reject_reason": it.reject_reason,
                        "has_mask": it.mask is not None,
                        "rerun": rerun,
                    }
                )
            return {
                "round": {
                    "active": self._active,
                    "pixel_budget": self._cfg.pixel_budget if self._cfg else None,
                    "max_wait_ms": self._cfg.max_wait_ms if self._cfg else None,
                    "threshold": self._cfg.threshold if self._cfg else None,
                    "queued": len(self._open),
                    "chunk_step_ms": round(self._chunk_step_delay * 1000),
                },
                "rerun_active_id": self._rerun_active_id,
                "items": items,
                "batches": [
                    {
                        "batch_id": b.batch_id,
                        "reason": b.reason,
                        "kind": b.kind,
                        "tensor_shape": list(b.tensor_shape),
                        "count": len(b.image_ids),
                        "image_ids": b.image_ids,
                        "dispatched_at": b.dispatched_at,
                        "chunk_image_id": b.chunk_image_id,
                        "chunk_index": b.chunk_index,
                        "tile_box": list(b.tile_box) if b.tile_box else None,
                        "padded_pixels": int(np.prod(b.tensor_shape)),
                    }
                    for b in self.batches
                ],
            }

    def get_mask(self, image_id: int) -> np.ndarray | None:
        with self._lock:
            it = self.items.get(image_id)
            return it.mask if it else None
