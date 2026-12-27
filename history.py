import json
from datetime import datetime
from pathlib import Path

import cv2 as cv

LOGS = Path.home() / "Library/Logs/MineHelper"


class History:
    def __init__(self, steps):
        self.name = datetime.now().strftime("mine-%Y%m%d-%H%M%S-%f")
        self.step = 1
        self.index = 0
        try:
            LOGS.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.trim("jsonl", 99)
        except OSError as exc:
            raise ValueError("无法创建本地日志，请检查目录权限") from exc
        self.record("start", steps=steps)

    @staticmethod
    def trim(ext, limit):
        # 只轮换本程序生成的时间戳文件。
        pattern = (
            "mine-????????-??????-??????"
            + ("-????" if ext == "png" else "")
            + "."
            + ext
        )
        for old in sorted(LOGS.glob(pattern))[:-limit]:
            old.unlink(missing_ok=True)

    def record(self, event, **data):
        row = dict(
            time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            step=self.step,
            event=event,
            **data,
        )
        try:
            with (LOGS / (self.name + ".jsonl")).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise ValueError("无法写入日志，请检查可用空间") from exc

    def save_crop(self, crop):
        self.index += 1
        filename = f"{self.name}-{self.index:04d}.png"
        try:
            self.trim("png", 199)
            if not cv.imwrite(str(LOGS / filename), crop):
                raise ValueError("无法保存矿区截图")
        except (OSError, cv.error) as exc:
            raise ValueError("无法保存矿区截图，请检查可用空间") from exc
        return filename

    def frame(self, event, img, b, meta=None):
        rows = sorted({r for r, c in b.cells})
        # 只保留矿区和道具栏，避开通知栏及其他页面。
        top = max(0, round(b.line + (rows[0] - 1.1) * b.pitch))
        bottom = min(len(img), round(b.line + 3 * b.pitch))
        filename = self.save_crop(img[top:bottom])
        self.record(
            event,
            image=filename,
            crop_top=top,
            size=list(img.shape[:2][::-1]),
            line=b.line,
            center=b.center,
            pitch=b.pitch,
            selected=b.selected,
            picks=b.picks,
            toolbar_picks=b.toolbar_picks,
            gold=b.gold,
            drills=b.drills,
            bombs=b.bombs,
            alarm=b.alarm,
            silver=b.silver,
            multiplier=b.multiplier,
            cave_depth=b.cave_depth,
            treasure=b.treasure,
            hard=sorted([list(p) for p in b.hard]),
            cells=["".join(b.cells[r, c] for c in range(6)) for r in rows],
            **(meta or {}),
        )
