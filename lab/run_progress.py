"""Thread-safe, display-only progress for the local single-job workspace."""
from dataclasses import dataclass, field
from html import escape
from threading import Event, Lock
from time import monotonic
from uuid import uuid4


STAGES = {
    "reading": "读取图片", "processing": "准备处理", "color": "彩笔预擦除",
    "cloud_encode": "准备百度上传图片", "cloud_auth": "百度鉴权",
    "cloud_request": "百度云端处理（已提交后可能计费）",
    "loading": "加载 AI 模型", "tiles": "AI 分块推理", "saving": "写入 AI 输出",
    "exporting": "保存图片及 Mask", "page_done": "本页完成", "page_error": "本页失败",
    "archive": "生成 ZIP", "complete": "ZIP 已生成，发布结果", "cancelled": "停止处理，保留已完成页",
}
ACTIVE = {"等待执行", "正在处理", "正在保存及打包", "正在取消"}


def duration(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class Run:
    token: str = ""
    status: str = "未执行"
    stage: str = "—"
    started: float = 0
    ended: float | None = None
    claimed: bool = False
    ready: bool = False
    ready_at: float | None = None
    publishing: bool = False
    archiving: bool = False
    final_export: bool = False
    cancel: Event = field(default_factory=Event)
    items: tuple = ()
    page: int = 0
    pages: int = 0
    done: int = 0
    total: int = 0
    tile_started: float | None = None
    remaining: int | None = None
    fraction: float = 0
    success: int = 0
    failed: int = 0
    stopped: int = 0


class RunProgress:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.lock = Lock()
        self.run = Run()

    def _active(self, token):
        return self.run.token == token and self.run.status in ACTIVE

    def _expire_waiting(self):
        # A disconnected browser may never submit the chained process event.
        r = self.run
        if r.status in ACTIVE and not r.claimed and self.clock() - r.started > 60:
            r.status = "已取消" if r.cancel.is_set() else "处理失败"
            r.stage = "等待执行超时"
            r.ended = self.clock()
        # The browser may disappear after inference but before its chained publish.
        # Never expire a publish that has actually started on the workspace queue.
        elif r.status in ACTIVE and r.ready and not r.publishing and self.clock() - r.ready_at > 120:
            r.status = "处理失败"
            r.stage = "结果发布超时，已保存的 ZIP 保留"
            r.ended = self.clock()

    def reserve(self):
        with self.lock:
            self._expire_waiting()
            if self.run.status in ACTIVE:
                raise ValueError("已有处理任务运行中或等待执行")
            self.run = Run(token=uuid4().hex, status="等待执行", stage="等待处理队列", started=self.clock())
            return self.run.token

    def claim(self, token):
        with self.lock:
            self._expire_waiting()
            if not self._active(token) or self.run.claimed:
                raise ValueError("处理任务已失效或已执行")
            r = self.run
            r.claimed = True
            if not r.cancel.is_set():
                r.status = "正在处理"
            r.stage = "准备处理参数"
            return r.cancel

    def set_items(self, token, items):
        with self.lock:
            if self._active(token):
                self.run.items = tuple(items)
                self.run.pages = len(items)

    @staticmethod
    def _can_cancel(r):
        return (r.status in ACTIVE and not r.final_export and not r.archiving and not r.ready
                and not r.publishing and not r.cancel.is_set())

    def request_cancel(self):
        with self.lock:
            self._expire_waiting()
            r = self.run
            if not self._can_cancel(r):
                return False
            r.cancel.set()
            r.status = "正在取消"
            return True

    def report(self, token, page, pages, stage, done=0, total=0):
        with self.lock:
            if not self._active(token) or not self.run.claimed or self.run.ready:
                return
            r = self.run
            now = self.clock()
            r.pages = pages
            if stage not in ("archive", "complete", "cancelled"):
                if page != r.page:
                    r.done = r.total = 0
                    r.tile_started = None
                r.page = page
            # The final exporting notification is sent BEFORE the final cancel
            # check. Once this lock closes the gate, no accepted request can
            # slip between that check and the irreversible writes.
            if page == pages and stage in ("exporting", "page_done", "page_error"):
                r.final_export = True
            r.stage = STAGES.get(stage, stage)
            r.remaining = None
            fraction = r.fraction
            if stage == "tiles" and total > 0 and 0 <= done <= total:
                if r.tile_started is None or done == 0:
                    r.tile_started = now
                r.done, r.total = done, total
                fraction = (page - 1 + 0.95 * done / total) / pages
                if 0 < done < total:
                    r.remaining = int((now - r.tile_started) / done * (total - done))
            elif stage in ("saving", "exporting"):
                fraction = (page - 1 + 0.95) / pages
            elif stage in ("page_done", "page_error"):
                fraction = page / pages
                if stage == "page_done":
                    r.success += 1
                else:
                    r.failed += 1
            elif stage in ("archive", "complete"):
                r.archiving = True
                if not r.cancel.is_set():
                    fraction = 0.99
            elif stage != "cancelled":
                fraction = (page - 1) / pages
            if r.cancel.is_set() or stage == "cancelled":
                r.status = "正在取消"
            elif stage in ("saving", "exporting", "archive", "complete"):
                r.status = "正在保存及打包"
            else:
                r.status = "正在处理"
            r.fraction = min(0.99, max(r.fraction, fraction))

    def mark_ready(self, token, rows):
        with self.lock:
            if not self._active(token) or not self.run.claimed:
                raise ValueError("处理任务已失效")
            r = self.run
            r.success = sum(row["status"] == "ok" for row in rows)
            r.failed = sum(row["status"] == "error" for row in rows)
            r.stopped = sum(row["status"] in ("cancelled", "skipped") for row in rows)
            r.archiving = True
            r.ready = True
            r.ready_at = self.clock()
            r.stage = "ZIP 已生成，发布结果"
            r.remaining = None
            if not r.cancel.is_set():
                r.status = "正在保存及打包"

    def can_commit(self, token):
        with self.lock:
            self._expire_waiting()
            return self._active(token) and self.run.ready and not self.run.publishing

    def begin_publish(self, token):
        with self.lock:
            self._expire_waiting()
            if not self._active(token) or not self.run.ready or self.run.publishing:
                return False
            self.run.publishing = True
            return True

    def finish(self, token, failed=False):
        with self.lock:
            if not self._active(token):
                return
            r = self.run
            if not failed and not r.publishing:
                return
            if failed:
                r.status = "处理失败"
            elif r.stopped:
                r.status = "已取消"
            elif r.failed:
                r.status = "部分处理失败" if r.success else "处理失败"
            else:
                r.status = "处理完成"
                r.fraction = 1
            r.stage = "结果发布失败，已保存的 ZIP 保留" if failed and r.ready else "—"
            r.remaining = None
            r.ended = self.clock()

    def snapshot(self):
        with self.lock:
            self._expire_waiting()
            r = self.run
            elapsed = 0 if not r.token else (r.ended if r.ended is not None else self.clock()) - r.started
            active = r.status in ACTIVE
            item = r.items[r.page - 1] if 0 < r.page <= len(r.items) else "—"
            return dict(status=r.status, stage=r.stage, active=active, cancelable=self._can_cancel(r), item=item,
                        page=r.page, pages=r.pages, done=r.done, total=r.total,
                        elapsed=elapsed, remaining=r.remaining, fraction=r.fraction,
                        success=r.success, failed=r.failed, stopped=r.stopped)


def progress_html(s):
    # All text originating from file names is escaped. The progress is display only.
    percent = int(s["fraction"] * 100)
    tiles = f'{s["done"]}/{s["total"]}' if s["total"] else "—"
    eta = duration(s["remaining"]) if s["remaining"] is not None else "—"
    return (
        '<div class="lab-progress-content" role="status" aria-live="polite">'
        f'<div><strong>{escape(s["status"])}</strong> · {escape(s["stage"])}'
        f' · {percent}%</div>'
        f'<progress max="100" value="{percent}" aria-label="整体处理进度"></progress>'
        f'<div class="lab-progress-item" title="{escape(s["item"], quote=True)}">'
        f'任务 {s["page"]}/{s["pages"]} · {escape(s["item"])}</div>'
        f'<div>分块 {tiles} · 累计 {duration(s["elapsed"])} · 本页剩余推理约 {eta}</div>'
        f'<div>成功 {s["success"]} · 失败 {s["failed"]} · 取消/跳过 {s["stopped"]}</div>'
        '</div>'
    )
