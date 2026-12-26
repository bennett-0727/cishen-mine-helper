from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QLabel,
    QListView,
    QStyle,
    QStyledItemDelegate,
)

STYLE = """
QWidget {color:#172643;font:14px "PingFang SC";}
QLabel,QCheckBox {background:transparent;}
QLabel#heading {font-size:25px;font-weight:700;letter-spacing:1px;}
QLabel#section {font-size:16px;font-weight:600;}
QLabel#subtitle {color:#475c7e;font-size:13px;}
QLabel#device {color:#00654c;background:rgba(221,255,242,200);border:1px solid rgba(255,255,255,210);border-radius:14px;padding:4px 14px;font-size:13px;font-weight:600;}
QLabel#device[warning="true"] {color:#984600;background:#fff1d6;}
QLabel#image {color:#263d61;background:rgba(255,255,255,94);border:1px solid rgba(255,255,255,218);border-radius:28px;}
QFrame#panel, QLabel#detail {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 rgba(255,255,255,209),stop:1 rgba(255,255,255,133));border:1px solid rgba(255,255,255,238);border-radius:20px;}
QLabel#detail {padding:8px 16px;}
QLabel#action {font-size:21px;font-weight:700;color:#104eb7;}
QLabel#tip {color:#265990;font-weight:600;font-size:13px;}
QPushButton,QComboBox,QSpinBox {border:1px solid rgba(255,255,255,220);border-radius:12px;background:rgba(255,255,255,172);padding:6px 14px;min-height:21px;selection-background-color:#1677ed;}
QComboBox {combobox-popup:0;padding-right:38px;background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 rgba(255,255,255,225),stop:1 rgba(240,247,255,160));}
QComboBox:on {border-color:#649bf5;background:#f1f7ff;}
QComboBox::drop-down {border:none;width:24px;}
QListView#choices {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 rgba(250,253,255,250),stop:1 rgba(229,237,255,246));border:1px solid #c9d9f5;border-radius:15px;padding:5px;outline:none;}
QPushButton {font-weight:600;color:#165cc2;}
QPushButton:hover,QComboBox:hover,QSpinBox:hover {background:rgba(255,255,255,235);}
QPushButton:pressed {background:#cde1ff;}
QPushButton:focus,QComboBox:focus,QSpinBox:focus {border-color:#7baefa;}
QPushButton#go,QPushButton#stop {font-size:15px;min-height:28px;border-radius:14px;}
QPushButton#go {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #167cf4,stop:1 #1655dc);color:white;border-color:#3e89fa;}
QPushButton#go:hover {background:#1363d9;}
QPushButton#go:pressed {background:#154fa8;}
QPushButton#stop {color:#b42f3d;background:#ffe5e8;}
QPushButton#stop:hover {background:#ffd6dd;}
QPushButton:disabled,QPushButton#go:disabled,QPushButton#stop:disabled,QSpinBox:disabled,QComboBox:disabled {background:rgba(202,214,232,115);color:#667895;border-color:rgba(255,255,255,148);}
QPushButton#step {font-size:19px;padding:4px 0px;min-height:25px;}
QPushButton#link {font-size:13px;color:#135ebd;background:rgba(216,233,255,170);border-radius:10px;padding:4px 11px;}
QPushButton#link:hover {background:#c4dfff;}
QPushButton#link:disabled {color:#7287a4;}
QListWidget {background:transparent;border:none;outline:0;font-size:13px;color:#344969;}
QListWidget::item {padding:4px 6px;border-radius:7px;}
QListWidget::item:selected,QListWidget::item:hover {background:rgba(192,218,255,142);color:#143b79;}
QScrollBar:vertical {background:transparent;width:7px;}
QScrollBar::handle:vertical {background:rgba(65,94,143,80);border-radius:3px;min-height:25px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QToolTip {background:#f6faff;color:#182844;padding:6px;}
"""


def backdrop(widget):
    p = QPainter(widget)
    w, h = widget.width(), widget.height()
    p.fillRect(widget.rect(), QColor("#eaf2ff"))
    for x, y, r, color in [
        (0.02, 0.1, 0.75, "#a8d5ff"),
        (0.94, 0.02, 0.75, "#c8bfff"),
        (0.64, 0.96, 0.66, "#b1ebed"),
        (0.95, 0.65, 0.42, "#d7ddff"),
    ]:
        g = QRadialGradient(QPointF(x * w, y * h), w * r)
        g.setColorAt(0, QColor(color))
        end = QColor(color)
        end.setAlpha(0)
        g.setColorAt(1, end)
        p.fillRect(widget.rect(), g)
    p.end()


class ChoiceDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(option.fontMetrics.horizontalAdvance(index.data()) + 52, 36)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(option.rect).adjusted(1, 1, -1, -1)
        current = index.row() == self.parent().currentIndex()
        active = option.state & (QStyle.State_Selected | QStyle.State_MouseOver)
        if active or current:
            p.setPen(Qt.NoPen)
            fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
            fill.setColorAt(0, QColor("#247cf1" if active else "#d2e6ff"))
            fill.setColorAt(1, QColor("#285bdc" if active else "#dfe8ff"))
            p.setBrush(fill)
            p.drawRoundedRect(rect, 10, 10)
        ink = QColor("#ffffff" if active else "#164790" if current else "#243854")
        if current:
            x, y = rect.left() + 17, rect.center().y()
            p.setPen(QPen(ink, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline(
                [QPointF(x - 5, y), QPointF(x - 1, y + 4), QPointF(x + 6, y - 4)]
            )
        p.setPen(ink)
        label = option.rect.adjusted(33, 0, -12, 0)
        p.drawText(
            label,
            Qt.AlignVCenter | Qt.AlignLeft,
            option.fontMetrics.elidedText(index.data(), Qt.ElideRight, label.width()),
        )
        p.restore()


class Selector(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        view = QListView(objectName="choices")
        view.setMouseTracking(True)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setView(view)
        self.setItemDelegate(ChoiceDelegate(self))
        self.setMaxVisibleItems(8)
        # Qt 将下拉列表挂在独立窗口，透明外框让列表圆角在展开时也能显示。
        popup = view.window()
        popup.setAttribute(Qt.WA_TranslucentBackground)
        popup.setFrameShape(QFrame.NoFrame)
        popup.setStyleSheet(
            "QFrame#selectorPopup {background:transparent;border:none;}"
        )
        popup.setObjectName("selectorPopup")

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x, y = self.width() - 18, self.height() / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#2775e9" if self.isEnabled() else "#a9b9d3"))
        p.drawRoundedRect(QRectF(x - 10, y - 10, 20, 20), 7, 7)
        p.setPen(QPen(Qt.white, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for d in (-1, 1):
            p.drawPolyline(
                [
                    QPointF(x - 3.3, y + 1.6 * d),
                    QPointF(x, y + 4.6 * d),
                    QPointF(x + 3.3, y + 1.6 * d),
                ]
            )
        p.end()


class Switch(QCheckBox):
    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 48, 26)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.54)
        y = (self.height() - 20) / 2
        p.setPen(QColor("#2057ab") if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor("#1378ed" if self.isChecked() else "#99a9c4"))
        p.drawRoundedRect(QRectF(1, y, 35, 20), 10, 10)
        p.setPen(Qt.NoPen)
        p.setBrush(Qt.white)
        p.drawEllipse(QRectF(18 if self.isChecked() else 3, y + 2, 16, 16))
        p.setPen(QColor("#233755"))
        p.drawText(
            self.rect().adjusted(43, 0, 0, 0),
            Qt.AlignVCenter | Qt.AlignLeft,
            self.text(),
        )
        p.end()


def gem():
    pix = QPixmap(84, 84)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    g = QLinearGradient(0, 0, 84, 84)
    g.setColorAt(0, QColor("#51caff"))
    g.setColorAt(1, QColor("#3842da"))
    p.setBrush(g)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(1, 1, 82, 82), 23, 23)
    for points, color in [
        ([(12, 35), (27, 19), (57, 19), (72, 35), (42, 67)], "#acddff"),
        ([(12, 35), (72, 35), (42, 67)], "#72aaff"),
        ([(29, 35), (42, 19), (55, 35)], "#ffffff"),
        ([(29, 35), (55, 35), (42, 67)], "#ecfbff"),
    ]:
        p.setBrush(QColor(color))
        p.drawPolygon([QPointF(*pt) for pt in points])
    p.end()
    pix.setDevicePixelRatio(2)
    label = QLabel()
    label.setPixmap(pix)
    return label


def fit_preview(label, pix, inset=0):
    # 在实际显示像素下裁圆角，保留高分屏上的细字和标注。
    dpr = label.devicePixelRatioF()
    size = (label.size() - QSize(inset * 2, inset * 2)) * dpr
    if size.isEmpty():
        return
    target = pix.size().scaled(size, Qt.KeepAspectRatio)
    result = QPixmap(target)
    result.fill(Qt.transparent)
    p = QPainter(result)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    path = QPainterPath()
    path.addRoundedRect(QRectF(result.rect()), 18 * dpr, 18 * dpr)
    p.setClipPath(path)
    p.drawPixmap(result.rect(), pix)
    p.end()
    result.setDevicePixelRatio(dpr)
    label.setPixmap(result)
