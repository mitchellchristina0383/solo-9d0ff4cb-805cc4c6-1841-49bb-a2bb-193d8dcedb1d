"""尺寸感知拼批核心。

两台线扫相机共用一台缺陷分割机。本模块负责：
- 开一轮时记录每批像素上限 / 最长凑批时间 / 分割阈值；
- 陆续到达的灰度图按到达先后（FIFO）排队凑批；
- 批内图补齐到共同的最大宽高，按补齐后的总像素（N × maxH × maxW）核算预算；
- 单图自身像素即超预算 -> 直接退回；
- 当前批再加一张会超预算 -> 先派当前批，新图开新批；
- 队首等待超过最长凑批时间 -> 看门狗强制派批；
- 派批时用 NumPy 对整批张量做一次向量化阈值分割，掩膜逐张裁回原尺寸。
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field

import numpy as np


class RoundNotActive(RuntimeError):
    """当前没有进行中的轮次。"""


class RoundAlreadyActive(RuntimeError):
    """已有进行中的轮次。"""


@dataclass
class RoundConfig:
    pixel_budget: int        # 每批补齐后的总像素上限
    max_wait_ms: int         # 最长凑批时间（队首等待超过即派批）
    threshold: int = 128     # 灰度分割阈值 (0-255)


@dataclass
class ImageItem:
    image_id: int
    name: str
    array: np.ndarray                # (H, W) uint8 原图
    arrival: float                   # time.monotonic() 到达时刻
    status: str = "queued"           # queued / batched / rejected
    batch_id: int | None = None
    tensor_shape: tuple | None = None  # (N, maxH, maxW)
    wait_ms: float | None = None     # 到达 -> 派批
    defect_pixels: int | None = None
    reject_reason: str | None = None
    mask: np.ndarray | None = None   # 裁回原尺寸的 0/1 掩膜

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


@dataclass
class BatchRecord:
    batch_id: int
    reason: str                      # budget_full / timeout / flush
    tensor_shape: tuple              # (N, maxH, maxW)
    image_ids: list
    dispatched_at: float             # time.time() 墙钟，用于页面显示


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


class Batcher:
    """线程安全的拼批器。Flask 层与自测共用同一套逻辑。"""

    def __init__(self, watchdog_interval_s: float = 0.05):
        self._lock = threading.RLock()
        self._cfg: RoundConfig | None = None
        self._active = False
        self._open: list[ImageItem] = []          # 正在凑的批（FIFO）
        self._image_ids = itertools.count(1)
        self._batch_ids = itertools.count(1)
        self.items: dict[int, ImageItem] = {}
        self.batches: list[BatchRecord] = []
        self._watchdog_interval = watchdog_interval_s
        self._stop_evt = threading.Event()
        self._watchdog: threading.Thread | None = None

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
            self._cfg = cfg
            self._active = True
            self._stop_evt.clear()
            self._watchdog = threading.Thread(target=self._watchdog_loop, daemon=True)
            self._watchdog.start()

    def stop_round(self) -> None:
        """结束轮次：把尚未凑满的尾批立即派出（flush）。"""
        with self._lock:
            if not self._active:
                raise RoundNotActive("当前没有进行中的轮次")
            if self._open:
                self._dispatch_locked(self._open, reason="flush")
                self._open = []
            self._active = False
            self._stop_evt.set()
        if self._watchdog:
            self._watchdog.join(timeout=2)
            self._watchdog = None

    def reset(self) -> None:
        with self._lock:
            if self._active:
                raise RoundAlreadyActive("轮次进行中，无法清空")
            self.items.clear()
            self.batches.clear()
            self._open = []
            self._cfg = None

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

    # ---------------- 状态快照 ----------------

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            items = []
            for it in sorted(self.items.values(), key=lambda x: x.image_id):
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
                    }
                )
            return {
                "round": {
                    "active": self._active,
                    "pixel_budget": self._cfg.pixel_budget if self._cfg else None,
                    "max_wait_ms": self._cfg.max_wait_ms if self._cfg else None,
                    "threshold": self._cfg.threshold if self._cfg else None,
                    "queued": len(self._open),
                },
                "items": items,
                "batches": [
                    {
                        "batch_id": b.batch_id,
                        "reason": b.reason,
                        "tensor_shape": list(b.tensor_shape),
                        "count": len(b.image_ids),
                        "image_ids": b.image_ids,
                        "dispatched_at": b.dispatched_at,
                    }
                    for b in self.batches
                ],
            }

    def get_mask(self, image_id: int) -> np.ndarray | None:
        with self._lock:
            it = self.items.get(image_id)
            return it.mask if it else None
