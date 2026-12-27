import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from glass import Selector, backdrop, fit_preview
from history import LOGS
from mine import Board, coverage, cv, decision, scan

NAMES = {"pick": "镐头", "drill": "钻头", "bomb": "炸药"}
LABELS = {
    "R": "岩",
    "T": "宝",
    "B": "蓝",
    "X": "箱",
    "Z": "箱¹",
    "P": "紫",
    "V": "紫¹",
    "W": "白",
    "S": "白¹",
    "K": "镐",
    "A": "炸",
    "F": "炸¹",
    "J": "钻",
    "G": "钻¹",
    "H": "镐²",
    "C": "2",
    "D": "1",
    "Y": "1",
    "?": "?",
    "_": "暗",
}


def marked(img, b, tool=None, pos=None, labels=True):
    h, w = img.shape[:2]
    pix = QPixmap.fromImage(
        QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
    )
    if not b:
        return pix
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    d = b.pitch
    font = QFont("PingFang SC")
    font.setPixelSize(round(0.28 * d))
    font.setBold(True)
    p.setFont(font)
    area = coverage(b.cells, tool, pos) if tool else []
    for cell, v in b.cells.items():
        x, y = b.point(cell)
        box = QRectF(x - 0.48 * d, y - 0.48 * d, 0.96 * d, 0.96 * d)
        if labels:
            p.setPen(QPen(QColor(255, 255, 255, 48), 1))
            p.drawRect(box)
            if v != ".":
                tag = QRectF(x - 0.46 * d, y - 0.46 * d, 0.44 * d, 0.37 * d)
                color = QColor(
                    "#222f39"
                    if v.islower() or v == "?"
                    else {
                        "P": "#8e288a",
                        "B": "#1655b4",
                        "X": "#996000",
                        "V": "#8e288a",
                        "K": "#935606",
                        "A": "#ac3425",
                        "F": "#ac3425",
                        "J": "#17659b",
                        "G": "#17659b",
                        "S": "#326477",
                        "W": "#326477",
                    }.get(v, "#44584f")
                )
                color.setAlpha(202)
                p.fillRect(tag, color)
                p.setPen(QColor("#b6bac4" if v.islower() else "#ffffff"))
                p.drawText(tag, Qt.AlignCenter, LABELS[v.upper()])
        if cell in area and cell != pos:
            p.fillRect(box, QColor(46, 235, 193, 60))
    if tool:
        x, y = b.point(pos)
        for color, width in [("#122e2c", 0.105), ("#59ffce", 0.06)]:
            p.setPen(QPen(QColor(color), d * width))
            p.drawEllipse(QRectF(x - 0.41 * d, y - 0.41 * d, 0.82 * d, 0.82 * d))
    p.end()
    return pix


def read_run(path):
    events = []
    for line in path.read_text(encoding="utf8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def summary(events):
    end = events[-1]
    # 旧日志没有逐步确认事件，只统计下一步已经开始或整轮结束的操作。
    plans = {}
    silver = set()
    mode = False
    for e in events:
        if e["event"] in ("initial", "after", "selected", "resumed"):
            mode = bool(e.get("silver"))
        elif e["event"] == "plan":
            plans[e["step"]] = e["tool"]
            if e.get("silver", mode):
                silver.add(e["step"])
    n = max(
        [end.get("confirmed", 0), max(plans, default=1) - 1]
        + [e["step"] for e in events if e["event"] == "confirmed"]
    )
    counts = Counter(tool for i, tool in plans.items() if i <= n)
    elapsed = (
        datetime.fromisoformat(end["time"]) - datetime.fromisoformat(events[0]["time"])
    ).total_seconds()
    text = f"已确认 {n} 步   ·   用时 {elapsed:.1f} 秒   ·   " + "   ".join(
        f"{v} {counts[k]}" for k, v in NAMES.items()
    )
    scaled = Counter(plans[i] for i in silver if i <= n)
    if scaled:
        text += "   ·   藏宝洞  " + "   ".join(
            f"{v} {scaled[k]}" for k, v in NAMES.items()
        )
    return text


def replay_entries(events):
    # 出洞后旧棋盘失效。旧日志缺少返回画面时，尽量使用本步切换道具后的截图。
    before = None
    plans = {}
    after = {}
    for e in events:
        kind = e["event"]
        if kind == "returned":
            before = None
        elif kind in ("initial", "resumed", "after"):
            before = e
            if kind == "after":
                after[e["step"]] = e
        elif kind == "selected":
            before = e
            step = e["step"]
            if step in plans and plans[step][0] is None:
                plans[step] = (e, plans[step][1])
        elif kind == "plan":
            # 同一步可能重选落点，只展示最终计划和它对应的棋盘。
            plans[e["step"]] = (before, e)
    return [(frame, plan, after.get(step)) for step, (frame, plan) in plans.items()]


def frame_board(e):
    rows = e["cells"]
    cells = {
        (r - len(rows) + 1, c): v
        for r, row in enumerate(rows)
        for c, v in enumerate(row)
    }
    return Board(
        cells, e["selected"], {}, e["center"], e["line"] - e["crop_top"], e["pitch"]
    )


class Review(QDialog):
    def paintEvent(self, event):
        backdrop(self)

    def __init__(self, parent, special):
        super().__init__(parent)
        self.special = special
        self.setWindowTitle("矿区助手 · 样本回放")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)
        self.sessions = Selector()
        header = QHBoxLayout()
        header.addWidget(QLabel("样本回放", objectName="heading"))
        header.addStretch()
        header.addWidget(self.sessions)
        layout.addLayout(header)
        self.stats = QLabel(objectName="tip")
        layout.addWidget(self.stats)
        pair = QHBoxLayout()
        self.images = []
        for title in ("操作前 · 原计划", "操作后"):
            col = QVBoxLayout()
            col.addWidget(QLabel(title, objectName="section"))
            pic = QLabel()
            pic.setFixedSize(346, 416)
            pic.setAlignment(Qt.AlignCenter)
            pic.setObjectName("image")
            col.addWidget(pic)
            self.images.append(pic)
            pair.addLayout(col)
        layout.addLayout(pair)
        self.detail = QLabel(objectName="detail")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(64)
        layout.addWidget(self.detail)
        nav = QHBoxLayout()
        self.prev = QPushButton("上一步")
        self.steps = Selector()
        self.next = QPushButton("下一步")
        nav.addWidget(self.prev)
        nav.addWidget(self.steps, 1)
        nav.addWidget(self.next)
        layout.addLayout(nav)
        self.prev.clicked.connect(
            lambda: self.steps.setCurrentIndex(self.steps.currentIndex() - 1)
        )
        self.next.clicked.connect(
            lambda: self.steps.setCurrentIndex(self.steps.currentIndex() + 1)
        )
        self.steps.currentIndexChanged.connect(self.display)
        for path in sorted(LOGS.glob("mine-*.jsonl"), reverse=True):
            try:
                events = read_run(path)
            except OSError:
                continue
            if not events:
                continue
            state = {"finish": "完成", "stop": "停止", "error": "暂停"}.get(
                events[-1]["event"], "未结束"
            )
            kind = "挖矿" if events[0].get("steps") else "预览样本"
            self.sessions.addItem(
                f"{events[0]['time'][:19].replace('T', ' ')}   ·   {kind}   ·   {state}",
                str(path),
            )
        # 自动预览会新建样本，打开回放时优先定位最近的实际操作。
        for i in range(self.sessions.count()):
            if "挖矿" in self.sessions.itemText(i):
                self.sessions.setCurrentIndex(i)
                break
        self.sessions.currentIndexChanged.connect(self.load)
        self.load()

    def load(self):
        self.steps.clear()
        self.prev.setEnabled(False)
        self.next.setEnabled(False)
        self.detail.setText("没有可回放的样本")
        self.stats.clear()
        for pic in self.images:
            pic.setText("暂无截图")
        if not self.sessions.currentData():
            return
        try:
            events = read_run(Path(self.sessions.currentData()))
        except OSError:
            return
        if not events:
            return
        self.stats.setText(summary(events))
        self.detail.setText(events[-1].get("message", "没有可回放的样本"))
        self.problem = events[-1].get("message", "")
        self.entries = replay_entries(events)
        self.steps.addItems(
            [
                f"第 {p['step']} 步   ·   {NAMES[p['tool']]}   ·   {p['reason']}"
                for _, p, _ in self.entries
            ]
        )
        self.steps.setCurrentIndex(len(self.entries) - 1)

    def display(self, i):
        if i < 0:
            return
        self.prev.setEnabled(i > 0)
        self.next.setEnabled(i + 1 < len(self.entries))
        before, p, after = self.entries[i]
        details = [
            f"原计划   {NAMES[p['tool']]}第 {p['pos'][1] + 1} 列   ·   {p['reason']}"
        ]
        for j, e in enumerate((before, after)):
            pic = self.images[j]
            if not e:
                pic.setText("没有操作后画面" if j else "没有返回普通矿山后的画面")
                continue
            path = LOGS / Path(e["image"]).name
            img = cv.imread(str(path)) if path.is_file() else None
            if img is None:
                pic.setText("截图已轮换")
                continue
            b = frame_board(e)
            pix = (
                marked(img, b, p["tool"], tuple(p["pos"])) if not j else marked(img, b)
            )
            fit_preview(pic, pix, 8)
            if not j:
                # 按原始截取位置补回边距，重新执行当前识别及选点，不访问手机。
                h = e["size"][1]
                top = e["crop_top"]
                try:
                    board = scan(
                        cv.copyMakeBorder(
                            img, top, h - top - len(img), 0, 0, cv.BORDER_CONSTANT
                        )
                    )
                    _, tool, pos, reason = decision(board, self.special)
                    details.append(
                        f"新版建议   {NAMES[tool]}第 {pos[1] + 1} 列   ·   黄线{'上方第 ' + str(-pos[0]) + ' 格' if pos[0] else '下方'}   ·   {reason}"
                    )
                except (ValueError, cv.error) as exc:
                    details.append(f"新版暂停   {exc}")
        if i == len(self.entries) - 1 and self.problem:
            details.append("暂停原因   " + self.problem)
        self.detail.setText("\n".join(details))
