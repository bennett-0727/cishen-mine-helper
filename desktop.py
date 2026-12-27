import subprocess
import sys
from collections import Counter
from threading import Event
from time import monotonic

from PySide6.QtCore import QDir, QLockFile, Qt, QThread, QTime, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from glass import STYLE, Selector, Switch, backdrop, fit_preview, gem
from history import LOGS
from mine import cv, decision, drill_threshold, run, scan, screenshot, tool_costs
from review import NAMES, Review, marked


class Worker(QThread):
    frame = Signal(object, object, object, object, int)
    result = Signal(str)

    def __init__(self, serial, steps, special):
        super().__init__()
        self.special = special
        self.serial = serial
        self.steps = steps
        self.stop = Event()
        self.latest = None

    def preview(self, img, board):
        # 只保留最新一帧，避免界面忙时排队积压大图。中间帧不计入已确认的操作。
        self.latest = (img, board)

    def run(self):
        try:
            run(self.serial, self.steps, self.stop, self.frame.emit, self.special, self.preview)
            self.result.emit("运行完成" if self.steps else "预览完成")
        except InterruptedError:
            self.result.emit("已停止")
        except (OSError, subprocess.SubprocessError):
            self.result.emit("已暂停，请检查 ADB 连接和手机授权")
        except (ValueError, cv.error) as exc:
            self.result.emit(f"已暂停，{exc}")


class Preview(QThread):
    # 空闲刷新只读内存帧，不产生回放记录，也不参与自动点击。
    def __init__(self, serial):
        super().__init__()
        self.serial = serial
        self.data = None

    def run(self):
        try:
            img = screenshot(["rtk", "proxy", "adb", "-s", self.serial], timeout=4)
            self.data = img, scan(img)
        except (OSError, ValueError, cv.error, subprocess.SubprocessError):
            return


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("矿区助手")
        self.setMinimumSize(876, 682)
        self.resize(936, 750)
        self.worker = None
        self.closing = False
        self.reader = None
        self.shown_device = None
        self.stale = False
        self.last_time = ""
        self.timer = QTimer(self)
        self.timer.setInterval(3000)
        self.timer.timeout.connect(self.refresh_preview)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(120)
        self.live_timer.timeout.connect(self.refresh_live)
        self.pix = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 18, 20, 18)
        layout.setSpacing(18)
        self.image = QLabel("等待矿区画面", objectName="image")
        self.image.setMinimumWidth(285)
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumHeight(1)
        layout.addWidget(self.image, 38)
        right = QVBoxLayout()
        right.setSpacing(9)
        layout.addLayout(right, 62)

        def row(*widgets, group=right):
            box = QHBoxLayout()
            for w in widgets:
                box.addWidget(w) if w else box.addStretch()
            group.addLayout(box)
            return box

        self.status = QLabel("待连接", objectName="device")
        row(gem(), QLabel("矿区助手", objectName="heading"), None, self.status)
        self.device = Selector()
        self.device.setMinimumWidth(242)
        self.device.currentIndexChanged.connect(self.change_device)
        self.refresh = QPushButton("刷新")
        self.refresh.clicked.connect(self.devices)
        self.preview = QPushButton("只读预览")
        self.preview.setToolTip("只读采集矿区截图，可在样本回放中复查")
        self.preview.clicked.connect(lambda: self.start(0))
        row(self.device, self.refresh, self.preview).setStretch(0, 1)
        panel = QFrame(objectName="panel")
        card = QVBoxLayout(panel)
        card.setContentsMargins(19, 13, 19, 13)
        card.setSpacing(6)
        self.labels = Switch("识别标注")
        self.labels.setChecked(True)
        self.labels.toggled.connect(self.paint_frame)
        row(QLabel("下一步建议", objectName="section"), None, self.labels, group=card)
        self.action = QLabel("等待识别", objectName="action")
        card.addWidget(self.action)
        self.reason = QLabel("青圈为落点，浅绿为预计覆盖范围")
        self.reason.setWordWrap(True)
        card.addWidget(self.reason)
        self.info = QLabel("青色圆环标出推荐落点", objectName="subtitle")
        self.info.setWordWrap(True)
        card.addWidget(self.info)
        right.addWidget(panel)
        controls = QFrame(objectName="panel")
        config = QVBoxLayout(controls)
        config.setContentsMargins(18, 12, 18, 12)
        config.setSpacing(8)
        right.addWidget(controls)
        self.allowed = {}
        for name in ("drill", "bomb"):
            box = Switch(NAMES[name])
            if name == "drill":
                box.setToolTip(
                    "多紫晶至少省 4 镐，单紫晶需搭配白石且至少省 5 镐"
                )
            else:
                box.setToolTip("菱形两格范围内至少两块紫晶，或一块紫晶搭配至少两块白石，至少省 5 镐")
            box.setChecked(True)
            box.toggled.connect(self.redraw_decision)
            self.allowed[name] = box

        self.steps = QSpinBox()
        self.steps.setButtonSymbols(QSpinBox.NoButtons)
        self.steps.setAlignment(Qt.AlignCenter)
        self.steps.setRange(1, 999)
        self.steps.setValue(10)
        self.steps.setSuffix(" 步")
        self.count = QLabel("已确认  0 步")
        self.less = QPushButton("−", objectName="step")
        self.more = QPushButton("+", objectName="step")
        for button, action, title in (
            (self.less, self.steps.stepDown, "减少步数"),
            (self.more, self.steps.stepUp, "增加步数"),
        ):
            button.setFixedWidth(34)
            button.setAccessibleName(title)
            button.clicked.connect(action)
        row(
            QLabel("本轮上限"),
            self.less,
            self.steps,
            self.more,
            None,
            *self.allowed.values(),
            group=config,
        )
        self.go = QPushButton("开始挖矿", objectName="go")
        self.go.clicked.connect(lambda: self.start(self.steps.value()))
        self.cancel = QPushButton("停止", objectName="stop")
        self.cancel.clicked.connect(self.halt)
        self.cancel.setEnabled(False)
        row(self.go, self.cancel, group=config).setStretch(0, 3)
        self.cancel.setMinimumWidth(115)
        self.stock = QLabel(
            "允许用金镐。根据镐头、钻头和炸药余量动态选点。", objectName="subtitle"
        )
        self.stock.setWordWrap(True)
        config.addWidget(self.stock)
        self.logs = QPushButton("打开日志")
        self.logs.clicked.connect(self.open_logs)
        self.stats = QLabel("已确认操作    镐头 0    钻头 0    炸药 0")
        activity = QFrame(objectName="panel")
        feed = QVBoxLayout(activity)
        feed.setContentsMargins(18, 12, 18, 12)
        feed.setSpacing(6)
        right.addWidget(activity, 1)
        self.stats.setObjectName("subtitle")
        self.count.setObjectName("tip")
        self.review = QPushButton("样本回放")
        self.review.clicked.connect(self.open_review)
        self.review.setObjectName("link")
        self.logs.setObjectName("link")
        row(
            QLabel("运行记录", objectName="section"),
            self.count,
            None,
            self.review,
            self.logs,
            group=feed,
        )
        feed.addWidget(self.stats)
        self.log = QListWidget()
        self.log.setMinimumHeight(70)
        self.log.setWordWrap(True)
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        feed.addWidget(self.log, 1)
        self.auto = Switch("自动刷新")
        self.auto.setChecked(True)
        self.auto.setToolTip("空闲时前台每 3 秒刷新；挖矿时自动显示实时识别画面")
        self.auto.toggled.connect(self.refresh_preview)
        self.stamp = QLabel("尚无画面", objectName="subtitle")
        row(self.stamp, None, self.auto)
        self.frame_data = None
        self.reset()
        self.devices()
        self.timer.start()

    def refresh_live(self):
        if not self.worker or not self.worker.isRunning() or self.isMinimized():
            return
        latest = self.worker.latest
        if latest is None:
            return
        img, b = latest
        if self.frame_data and img is self.frame_data[0]:
            return
        # 棋盘变化后及时撤掉旧落点；右侧建议、库存及计数只接受正式报告。
        tool = pos = None
        if self.frame_data and self.frame_data[1].cells == b.cells:
            tool, pos = self.frame_data[2:]
        self.frame_data = (img, b, tool, pos)
        self.last_time = QTime.currentTime().toString("HH:mm:ss")
        self.stamp.setText(f"实时画面  {self.last_time}")
        self.paint_frame()

    def refresh_preview(self):
        if (
            self.closing
            or self.worker
            or self.reader
            or not self.auto.isChecked()
            or not self.device.currentData()
            or not self.isActiveWindow()
            or self.isMinimized()
        ):
            return
        self.reader = Preview(self.device.currentData())
        self.reader.finished.connect(self.preview_ready)
        self.reader.start()

    def preview_ready(self):
        job = self.reader
        self.reader = None
        job.deleteLater()
        if self.closing:
            if not self.worker:
                self.close()
            return
        if (
            self.worker
            or job.serial != self.device.currentData()
            or not self.auto.isChecked()
        ):
            return
        if job.data is None:
            self.mark_stale()
            return
        self.stale = False
        self.frame_data = (*job.data, None, None)
        self.last_time = QTime.currentTime().toString("HH:mm:ss")
        self.redraw_decision()
        if self.status.text() in ("待预览", "预览完成"):
            self.status.setText("预览完成")

    def mark_stale(self):
        self.stale = True
        self.stamp.setText(
            f"保留上次画面  {self.last_time}" if self.pix else "等待识别矿区"
        )
        self.action.setText("等待更新")
        self.reason.setText("暂未识别到稳定矿区")
        if self.frame_data:
            img, b, _, _ = self.frame_data
            self.frame_data = (img, b, None, None)
            self.paint_frame()

    def redraw_decision(self):
        if self.frame_data and not self.stale:
            img, b, _, _ = self.frame_data
            try:
                _, tool, pos, _ = decision(b, self.special())
            except ValueError:
                tool = pos = None
            self.render_frame(img, b, tool, pos, False)

    def change_device(self):
        serial = self.device.currentData()
        if serial != self.shown_device:
            self.shown_device = serial
            self.frame_data = self.pix = None
            self.last_time = ""
            self.image.setText("等待矿区画面")
            self.stamp.setText("尚无画面")
            self.stock.setText("允许用金镐。等待识别库存。")
            self.reset()
        if serial and not self.worker:
            QTimer.singleShot(0, lambda: self.start(0))

    def open_review(self):
        dialog = Review(self, self.special())
        dialog.exec()
        dialog.deleteLater()

    def open_logs(self):
        if not LOGS.is_dir() or not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(LOGS))
        ):
            self.note("未找到日志目录，请先执行预览")

    def note(self, msg):
        self.log.addItem(QTime.currentTime().toString("HH:mm:ss") + "    " + msg)
        if self.log.count() > 1100:
            self.log.takeItem(0)
        self.log.scrollToBottom()

    def special(self):
        return tuple(k for k, w in self.allowed.items() if w.isChecked())

    def reset(self):
        self.uses = Counter()
        self.pending = None
        self.pending_mode = False
        self.confirmed = 0
        self.started = monotonic()
        self.stats.setText("已确认操作    镐头 0    钻头 0    炸药 0")
        self.reason.setText("青圈为落点，浅绿为预计覆盖范围")
        if self.pix:
            self.stamp.setText(f"正在更新 · 上次画面  {self.last_time}")
        self.action.setText("等待识别")
        self.info.setText("数字表示剩余镐数，灰色标签表示未点亮")
        self.count.setText("已确认  0 步")
        self.status.setProperty("warning", False)
        self.status.style().polish(self.status)
        self.status.setText("待预览")

    def devices(self):
        serial = self.device.currentData()
        self.device.blockSignals(True)
        self.device.clear()
        try:
            output = subprocess.check_output(
                ["rtk", "proxy", "adb", "devices", "-l"], text=True, timeout=5
            )
            for line in output.splitlines():
                parts = line.split()
                if len(parts) > 1 and parts[1] == "device":
                    model = next(
                        (p[6:] for p in parts if p.startswith("model:")), "Android"
                    )
                    self.device.addItem(f"{model}  ·  {parts[0]}", parts[0])
        except (OSError, subprocess.SubprocessError):
            self.note("ADB 不可用")
        index = self.device.findData(serial)
        if index >= 0:
            self.device.setCurrentIndex(index)
        self.device.blockSignals(False)
        self.change_device()
        ready = bool(self.device.count())
        self.status.setText("待预览" if ready else "未连接")
        self.go.setEnabled(ready)
        self.preview.setEnabled(ready)
        if not ready:
            self.note("请连接手机，允许 USB 调试后刷新")

    def start(self, steps):
        if self.closing or self.worker or not self.device.currentData():
            return
        self.reset()
        self.status.setText("挖矿中" if steps else "识别中")
        self.note(f"开始挖矿，上限 {steps} 步" if steps else "读取手机画面，不执行点击")
        for w in (
            self.preview,
            self.refresh,
            self.go,
            self.steps,
            self.less,
            self.more,
            self.device,
            self.review,
            *self.allowed.values(),
        ):
            w.setEnabled(False)
        self.cancel.setEnabled(True)
        self.worker = Worker(self.device.currentData(), steps, self.special())
        self.worker.frame.connect(self.show_frame)
        self.worker.result.connect(self.result)
        self.worker.finished.connect(self.finished)
        self.worker.start()
        if steps:
            self.live_timer.start()

    def halt(self):
        if self.worker:
            self.worker.stop.set()
            self.status.setText("正在停止")
            self.cancel.setEnabled(False)

    def result(self, msg):
        self.live_timer.stop()
        self.update_stats()
        self.status.setText(msg.split("，")[0])
        self.status.setProperty("warning", msg.startswith("已暂停"))
        self.status.style().polish(self.status)
        self.note(msg)
        if msg.startswith("已暂停") or msg == "已停止":
            self.mark_stale()
            self.info.setText("已停止点击，详情见运行记录")

    def finished(self):
        self.live_timer.stop()
        self.worker.deleteLater()
        self.worker = None
        self.cancel.setEnabled(False)
        for w in (
            self.preview,
            self.refresh,
            self.go,
            self.steps,
            self.less,
            self.more,
            self.device,
            self.review,
            *self.allowed.values(),
        ):
            w.setEnabled(True)
        if self.closing and not self.reader:
            self.close()

    def update_stats(self):
        elapsed = monotonic() - self.started
        counts = "    ".join(
            f"{v} {self.uses[False, k] + self.uses[True, k]}" for k, v in NAMES.items()
        )
        avg = f"    ·    {elapsed / self.confirmed:.2f} 秒/步" if self.confirmed else ""
        text = f"{counts}    ·    {elapsed:.1f} 秒{avg}"
        # 藏宝洞（×2 及以上）的操作单独列出，便于按倍率核对实际消耗。
        if any(self.uses[True, k] for k in NAMES):
            silver = "    ".join(f"{v} {self.uses[True, k]}" for k, v in NAMES.items())
            text += f"    ·    藏宝洞  {silver}"
        self.stats.setText(text)

    def show_frame(self, img, b, tool, pos, n):
        if n > self.confirmed and self.pending:
            self.uses[self.pending_mode, self.pending] += 1
        self.confirmed = n
        self.pending = tool
        self.pending_mode = bool(b.silver) if b and tool else False
        self.update_stats()
        self.count.setText(f"已确认  {n} 步")
        if img is None or b is None:
            self.mark_stale()
            return
        self.last_time = QTime.currentTime().toString("HH:mm:ss")
        self.render_frame(img, b, tool, pos, True)

    def render_frame(self, img, b, tool, pos, record):
        self.stale = False
        self.stamp.setText(f"最近画面  {self.last_time}")
        if b:
            cells = list(b.cells.values())
            inventory = [
                str(v) if v is not None else "?"
                for v in (b.picks, b.gold, b.drills, b.bombs)
            ]
            drill, bomb = tool_costs(b)
            self.stock.setText(
                f"普通镐 {inventory[0]}    金镐 {inventory[1]}    钻头 {inventory[2]}    炸药 {inventory[3]}    ·    允许用金镐"
            )
            self.stock.setToolTip(
                "？表示库存未确认，不代表没有收获。该道具暂不使用。\n"
                f"钻头多紫晶需省 {drill_threshold(drill, 2)} 镐，单紫晶搭配白石需省 {drill_threshold(drill, 1)} 镐。"
                f"炸药需省 {bomb} 镐，至少两块紫晶或一紫两白。纯白石不用特殊道具。"
            )
            chests = sum(v in "XxZz" for v in cells)
            chest_text = f"    ·    宝箱  {chests}" if chests else ""
            supplies = "".join(
                f"    ·    {name}格 {count}"
                for symbols, name in (("JjG", "钻头"), ("AaF", "炸药"))
                if (count := sum(v in symbols for v in cells))
            )
            self.info.setText(
                f"可见紫晶  {sum(v in 'PpV' for v in cells)}    ·    白石  {sum(v in 'WwS' for v in cells)}    ·    镐头  {sum(v in 'KkHh' for v in cells)}    ·    蓝晶  {sum(v in 'Bb' for v in cells)}{chest_text}{supplies}    ·    当前  {NAMES[b.selected]}"
            )
        if tool:
            if b.multiplier > 1:
                hint = f"藏宝洞 ×{b.multiplier} · 消耗和奖励 ×{b.multiplier}"
                if b.cave_depth is not None:
                    hint += f" · 剩余深度 {b.cave_depth} 米"
                hint += "   "
            elif b.alarm:
                hint = "红灯提示附近有宝物  ·  "
            else:
                hint = ""
            reason = decision(b, self.special())[3]
            self.reason.setText(hint + reason)
            desc = f"{NAMES[tool]}   ·   第 {pos[1] + 1} 列   ·   " + (
                f"黄线上方第 {-pos[0]} 格" if pos[0] else "黄线下方"
            )
            self.action.setText(desc)
            if record:
                # 重选工具仍属同一步，用已确认步数编号，预览不计步。
                steps = self.worker.steps if self.worker else 0
                prefix = f"第 {self.confirmed + 1}/{steps} 步" if steps else "只读预览"
                detail = f"  ·  {reason}" if tool in ("drill", "bomb") or "补给" in reason else ""
                self.note(f"{prefix}    {desc}{detail}")
        else:
            self.action.setText("本轮结束" if record else "等待可操作格")
            self.reason.setText("已显示本轮最后一帧，可在样本回放中核对")
        self.frame_data = (img, b, tool, pos)
        self.paint_frame()

    def paint_frame(self):
        if self.frame_data:
            self.pix = marked(*self.frame_data, self.labels.isChecked())
            self.fit()

    def paintEvent(self, event):
        backdrop(self)

    def fit(self):
        if self.pix:
            fit_preview(self.image, self.pix, 10)

    def resizeEvent(self, event):
        self.fit()
        QTimer.singleShot(0, self.log.scrollToBottom)

    def closeEvent(self, event):
        self.timer.stop()
        if self.worker or self.reader:
            self.closing = True
            self.halt()
            event.ignore()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("矿区助手")
    lock = QLockFile(QDir.tempPath() + "/mine-helper-desktop.lock")
    if not lock.tryLock(0):
        QMessageBox.information(None, "矿区助手", "已有窗口正在运行")
        sys.exit()
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window()
    window.show()
    sys.exit(app.exec())
