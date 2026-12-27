import argparse
import heapq
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from time import monotonic

import cv2 as cv
import numpy as np

from history import History
from live import Live

ROOT = Path(__file__).resolve().parent
ICONS = {
    k: cv.resize(
        cv.imread(str(ROOT / (k + ".png")), 0),
        None,
        fx=0.51,
        fy=0.51,
        interpolation=cv.INTER_AREA,
    )
    for k in (
        "purple",
        "white",
        "white_crack",
        "purple_crack",
        "bomb_crack",
        "drill_crack",
        "blue",
        "chest",
        "chest_crack",
        "reward",
        "crack",
        "drill",
        "bomb",
        "header",
        "jade",
        "treasure_warning",
        "dismiss",
        "sale",
        "gold_title",
        "gold_cost",
        "super_title",
        "super_cost",
        "silver_title",
        "silver_go",
        "silver_offer",
        "silver_mode",
        "exit_warn",
        "exit_confirm",
        "exit_cancel",
        "cave_return",
    )
}


# 格内道具使用半尺寸灰度特征，与底部工具栏图标分开匹配。
PICKUPS = {"J": "钻头", "G": "钻头", "A": "炸药", "F": "炸药"}
CRACKED_PICKUPS = {"F": "A", "G": "J", "Z": "X"}
for key in ("drill_pickup", "bomb_pickup"):
    ICONS[key] = cv.imread(str(ROOT / (key + ".png")), 0)

ICONS["reward_top"] = ICONS["reward"][:24]
ICONS["purple_top"] = ICONS["purple"][:24]
ICONS["white_top"] = ICONS["white"][:26]
ICONS["white_crack_top"] = ICONS["white_crack"][:26]
ICONS["white_left"] = ICONS["white"][:, :26]

# 同尺寸尚无实测降幅时按每镐约 2 点耐久估算，剩余 2 点时露出奖励。
TREASURE_DURABILITY = {2: 8, 3: 18, 4: 32}


DIGITS = np.asarray(
    np.hsplit(cv.imread(str(ROOT / "digits.png"), 0), 10), dtype=np.float32
)


def read_bombs(img, center, pitch):
    # 以炸药图标为锚点，分离右下方白色库存数字；缺位、粘连或模糊时禁用炸药。
    x, y = center
    scale = pitch / 157
    patch = img[
        y + round(26 * scale) : y + round(65 * scale),
        x - round(24 * scale) : x + round(77 * scale),
    ]
    if not patch.size:
        return None
    mask = cv.inRange(cv.resize(patch, (101, 39)), (155, 155, 155), (255, 255, 255))
    parts = sorted(
        (x, y, w, h)
        for x, y, w, h, _ in cv.connectedComponentsWithStats(mask)[2][1:]
        # 三个窄数字（如 111）左侧会露出工具图案，排除左边缘的宽装饰。
        if 21 <= h <= 32 and not (x < 12 and w > 40)
    )
    if not 1 <= len(parts) <= 3 or not 89 <= sum(parts[-1][::2]) <= 97:
        return None
    result = 0
    for x, y, w, h in parts:
        if not 7 <= w <= 23 or not 3 <= y <= 12:
            return None
        digit = cv.resize(mask[y : y + h, x : x + w], (18, 27))
        errors = np.mean(abs(DIGITS - digit), axis=(1, 2))
        first, second = errors.argsort()[:2]
        if (
            errors[first] > 48
            or errors[second] - errors[first] < 8
            or (w < 13) != (first == 1)
        ):
            return None
        result = 10 * result + int(first)
    return result


def read_number(patch, capacity=False, threshold=155):
    # 顶部普通镐只取“当前/上限”左边的数字。下方钻头裁掉按钮的白色边框。
    if not patch.size:
        return None
    mask = cv.inRange(patch, (threshold,) * 3, (255,) * 3)
    parts = sorted(
        (x, y, w, h)
        for x, y, w, h, _ in cv.connectedComponentsWithStats(mask)[2][1:]
        if 11 <= h <= 17 and 4 <= w <= 13
    )
    if capacity:
        if len(parts) < 5:
            return None
        parts = parts[:-4]
    if not 1 <= len(parts) <= 5:
        return None
    number = 0
    for x, y, w, h in parts:
        digit = cv.resize(mask[y : y + h, x : x + w], (18, 27))
        errors = np.mean(abs(DIGITS - digit), axis=(1, 2))
        first, second = errors.argsort()[:2]
        if (
            errors[first] > 56
            or errors[second] - errors[first] < 4
            or (w <= 6) != (first == 1)
        ):
            return None
        number = number * 10 + int(first)
    return number


def read_inventory_number(patch):
    # 视频压缩可能让数字边缘少一列。仅在原读数失败时复查，两次结果一致才采信。
    value = read_number(patch)
    if value is not None:
        return value
    retry = read_number(patch, threshold=145)
    return retry if retry is not None and retry == read_number(patch, threshold=150) else None


@dataclass
class Board:
    cells: dict
    selected: str
    tools: dict
    center: int
    line: int
    pitch: float
    bombs: int | None = None
    hard: set = field(default_factory=set)
    alarm: bool = False
    treasure: tuple[int, int, int, int] | None = None

    picks: int | None = None
    gold: int | None = None
    drills: int | None = None
    multiplier: int = 1
    cave_depth: int | None = None
    treasure_drop: int | None = None
    toolbar_picks: int | None = None

    @property
    def silver(self):
        # 兼容日志与回放：任意倍率的藏宝洞都按 silver 记录。
        return self.multiplier > 1

    def point(self, pos):
        r, c = pos
        return round(self.center + (c - 2.5) * self.pitch), round(
            self.line + (r + 0.5) * self.pitch
        )


def match(gray, name):
    icon = ICONS[name]
    _, score, _, (x, y) = cv.minMaxLoc(
        cv.matchTemplate(gray, icon, cv.TM_CCOEFF_NORMED)
    )
    return score, x + icon.shape[1] // 2, y + icon.shape[0] // 2


def classify(tile, near_lamp=False, near_depth=False, multiplier=1):
    # 警报灯光晕会覆盖右上格的右半部分，仅从左侧取底色，图标仍用整格识别。
    edge = 30 if near_lamp else 68
    b, g, r = map(float, np.median(tile[12:68:2, 12:edge:2], axis=(0, 1)))
    # 极暗低彩度的暗影空格与普通空地不同：不能放置炸药/钻头，标为 "_"。
    if max(b, g, r) < 30 and abs(b - r) < 12:
        return "_"
    # 白银矿山的空地为蓝色渐变，靠近黄线时比普通矿区更亮。
    if b > r + 7 and g > r + 5 and (g < 83 or b > g + 24):
        return "." if g > 40 else "?"
    # 超级矿山红色空地的绿蓝分量接近。暗黄土亮度低，绿色仍接近红蓝中点。
    if multiplier == 50 and r > b + 20 and abs(g - b) < 12 and g - b < 0.3 * (r - b):
        return "."
    # 黄金矿山空地偏棕，绿蓝差小于同高度的黄土。
    if multiplier == 5 and r > b + 14 and 0 <= g - b < 21:
        return "."
    if r > b + 11:
        kind = "Y" if r > 77 else "y"
    # 灯下暗空格的蓝通道在 24 附近波动，保留余量，避免误判为暗水泥。
    elif abs(b - r) < 12 and b > 30:
        kind = "C" if b > 72 else "c"
    else:
        return "?"
    gray = cv.cvtColor(tile[8:72, 8:72], cv.COLOR_BGR2GRAY)
    # 先识别已裂的水泥底资源，避免将它们当成普通水泥。
    if kind == "C":
        # 水泥底宝箱首镐只敲裂；实测裂纹匹配约 0.95，完整宝箱与普通宝箱不超过 0.86。
        if match(gray, "chest_crack")[0] > 0.89:
            return "Z"
        # 边列缩放会降低裂纹匹配度，临界时还要明显比完整紫晶更像已裂紫晶。
        cracked = match(gray, "purple_crack")[0]
        if cracked > 0.87 or (cracked > 0.82 and cracked - match(gray, "purple")[0] > 0.10):
            return "V"
        # 水泥底补给第一镐只敲裂，保留类型以便确认扣镐并规划补挖。
        if match(gray, "bomb_crack")[0] > 0.84:
            return "F"
        if match(gray, "drill_crack")[0] > 0.84:
            return "G"
        cracked = match(gray, "white_crack")[0]
        # 深度数字遮住下半部时，额外核对上半部裂纹，避免把完整白石当成已裂。
        if cracked > 0.89 or (
            near_depth and cracked > 0.75 and match(gray[:44], "white_crack_top")[0] > 0.90
        ):
            return "S"
    for name, symbol in [("purple", "P"), ("white", "W")]:
        score = match(gray, name)[0]
        if score > 0.64:
            return symbol if kind.isupper() else symbol.lower()
        if near_depth and symbol == "P":
            top = match(gray[:44], "purple_top")[0]
            if top > (0.90 if score <= 0.50 else 0.86):
                return symbol if kind.isupper() else symbol.lower()
            # 深度数字压住暗紫晶下半部时，临界纹理还须有成片紫色，避免误认暗土。
            if kind in ("y", "c") and top > 0.85:
                hsv = cv.cvtColor(tile[12:54, 12:68], cv.COLOR_BGR2HSV)
                if cv.countNonZero(cv.inRange(hsv, (135, 90, 40), (170, 255, 255))) > 250:
                    return "p"
        # 飞土会短暂挡住下半块，只对疑似白石的亮黄格补验上半图案。
        if (
            symbol == "W"
            and kind == "Y"
            and score > 0.50
            and match(gray[:44], "white_top")[0] > 0.86
        ):
            return "W"
    # 第 1 列黄线上方的深度数字会挡住矿石下半部，补验白石和镐头的上半图案。
    if near_depth and match(gray[:44], "white_top")[0] > 0.83:
        return "W" if kind.isupper() else "w"
    if near_depth and kind in ("Y", "y") and match(gray[:44], "reward_top")[0] > 0.83:
        return "K" if kind.isupper() else "k"
    # 右上角灯光遮住白石右侧，只在该位置补匹配左侧纹理。
    if near_lamp and kind in ("y", "c") and match(gray, "white_left")[0] > 0.68:
        return "w"
    # 格内奖励的明暗由底色决定，暗格不可直接点击。
    small = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    for name, symbol in (("bomb_pickup", "A"), ("drill_pickup", "J")):
        if match(small, name)[0] > 0.72:
            return symbol if kind.isupper() else symbol.lower()
    # 蓝水晶模板较宽，格心偏移几像素时需要保留两侧边缘。
    if (
        kind in ("Y", "y")
        and match(cv.cvtColor(tile, cv.COLOR_BGR2GRAY), "blue")[0] > 0.72
    ):
        return "B" if kind == "Y" else "b"
    if kind in ("Y", "y", "C", "c") and match(gray, "chest")[0] > 0.8:
        return "X" if kind.isupper() else "x"
    # 仅在一镐黄块上优先回收镐头，暗格不直接点击。
    if kind in ("Y", "y") and match(gray, "reward")[0] > 0.70:
        return "K" if kind == "Y" else "k"
    if kind == "C" and match(gray, "crack")[0] > 0.72:
        return "D"
    # 水泥底镐头单独标注，仍需两镐，不作为一镐可回收的奖励。
    if kind in ("C", "c") and match(gray, "reward")[0] > 0.80:
        return "H" if kind == "C" else "h"
    return kind


class CaveHint(ValueError):
    def __init__(self, region):
        super().__init__("疑似藏宝洞，无法核实消耗倍率，已结束本轮")
        self.region = region


def _revealed_treasure(region, gray, rows):
    # 奖励露出时红条消失，换成木框和成堆宝石；找边缘密集且亮色宝石占比高的网格方块。
    edges = (cv.Canny(gray, 50, 130) > 0).astype(np.uint8)
    hsv = cv.cvtColor(region, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)
    b, g, r = (ch.astype(np.int16) for ch in cv.split(region))
    gems = (
        (
            (((h >= 35) & (h <= 130)) | ((h >= 140) & (h <= 179)))
            & (s > 70)
            & (v > 120)
        )
        # 橙色和金色奖励与黄土色相接近，额外要求高亮和高饱和度，仍须通过木框校验。
        | ((h >= 5) & (h < 35) & (s > 75) & (v > 180))
        | ((v > 190) & (s < 55))
    ).astype(np.uint8)
    # 奖励露出时外圈是木框：边缘不应是青色背景或高亮飞溅宝石；否则多为采矿奖励动画。
    teal = ((b > r + 5) & (g > r + 3) & (v < 160)).astype(np.uint8)
    bright = (((v > 150) & (s > 50)) | (v > 200)).astype(np.uint8)
    edge_sum = cv.integral(edges)
    gem_sum = cv.integral(gems)
    teal_sum = cv.integral(teal)
    bright_sum = cv.integral(bright)

    def box_sum(table, x, y, side_):
        return (
            table[y + side_, x + side_]
            - table[y, x + side_]
            - table[y + side_, x]
            + table[y, x]
        )

    for size in (4, 3, 2):
        side = 80 * size
        area = side * side
        border = max(4, side // 10)
        inner = side - 2 * border
        ring = area - inner * inner
        for i in range(rows + 2 - size):
            y = i * 80
            for j in range(7 - size):
                x = j * 80
                edge = box_sum(edge_sum, x, y, side) / area
                if edge < 0.12:
                    continue
                gem = box_sum(gem_sum, x, y, side) / area
                if gem < 0.09 or edge * gem < 0.012:
                    # 实机 4×4 深色奖励亮点少，须同时看到中央蓝黑晶堆和底部两侧紫色碎晶。
                    if size != 4:
                        continue
                    # 相邻候选框会重叠三列，左右两侧都要有连续的竖向框边。
                    frame = edges[y + 20 : y + 290, x : x + side]
                    if any(strip.sum(axis=0).max() < 160 for strip in (frame[:, :30], frame[:, -30:])):
                        continue
                    core = hsv[y + 90 : y + 230, x + 50 : x + 270]
                    base = hsv[y + 246 : y + 290, x + 40 : x + 280]
                    dark = cv.inRange(core, (110, 25, 46), (135, 255, 174))
                    purple = cv.inRange(base, (136, 116, 81), (169, 255, 255))
                    if cv.countNonZero(dark) < dark.size * 0.40 or any(
                        cv.countNonZero(part) < part.size * 0.03 for part in np.hsplit(purple, 2)
                    ):
                        continue
                teal_ring = (
                    box_sum(teal_sum, x, y, side)
                    - box_sum(teal_sum, x + border, y + border, inner)
                ) / ring
                if teal_ring > 0.10:
                    continue
                bright_ring = (
                    box_sum(bright_sum, x, y, side)
                    - box_sum(bright_sum, x + border, y + border, inner)
                ) / ring
                if bright_ring > 0.08:
                    continue
                return i - rows, j, size, 0
    return None


def _treasure_cells(treasure):
    if not treasure:
        return {}
    r, c, size, progress = treasure
    return {
        (r + dr, c + dc): "R" if progress else "T"
        for dr in range(size) for dc in range(size)
    }


def find_treasure(region, rows):
    # 先查大框，避免把大块左上部分误认作小块。不同尺寸按同款素材等比例匹配。
    gray = cv.cvtColor(region, cv.COLOR_BGR2GRAY)
    # 红字提示和飞溅紫晶可能同时满足奖励判据。整帧暂不可用，等遮挡消失后再选点。
    if match(gray[:, 120:360], "treasure_warning")[0] > 0.72:
        raise ValueError("附近有宝藏提示遮挡矿区，等待画面恢复")
    gold = cv.inRange(region, (0, 90, 160), (115, 212, 255))
    red = cv.inRange(region, (0, 18, 120), (90, 108, 220))
    possible_frame = False
    for size in (4, 3, 2):
        side = 80 * size
        for i in range(rows + 2 - size):
            for j in range(7 - size):
                x, y = j * 80, i * 80
                top = gold[max(0, y - 8) : y + 12, x + 16 : x + side - 16]
                if np.max(np.count_nonzero(top, axis=1)) < side * 0.65:
                    continue
                possible_frame = True
                bar = red[
                    y + round(side * 0.75) : y + round(side * 0.92),
                    x + 7 : x + side - 7,
                ]
                # 只量连续的水平红条，排除边框两侧的红色光晕。
                parts = cv.connectedComponentsWithStats(bar)[2][1:]
                width = max(
                    (
                        int(w)
                        for left, _, w, h, _ in parts
                        if left < side * 0.20 and 3 <= h <= side * 0.09 and w >= h
                    ),
                    default=0,
                )
                if width >= 6:
                    # 保留 1% 精度：4×4 每镐约降 3.1%，5% 量化会让相邻两镐读出相同值。
                    remaining = min(100, max(1, round(width / (side * 0.8) * 100)))
                    return i - rows, j, size, remaining
        scale = 2 / size
        score, x, y = match(cv.resize(gray, None, fx=scale, fy=scale), "jade")
        if score > 0.83:
            i, j = round((y - 47) / (80 * scale)), round((x - 80) / (80 * scale))
            if 0 <= i <= rows + 1 - size and 0 <= j <= 6 - size:
                tile = region[i * 80 : i * 80 + side, j * 80 : j * 80 + side]
                if (
                    cv.countNonZero(cv.inRange(tile, (35, 125, 0), (215, 255, 125)))
                    > 350
                ):
                    return i - rows, j, size, 0
    revealed = _revealed_treasure(region, gray, rows)
    if revealed:
        return revealed
    if possible_frame:
        raise ValueError("宝石矿边框已出现，未确认进度条")
    return None


def reward_prompt(img, *, scores=None):
    # 奖励弹窗跟随屏幕宽度缩放，不受黄线两端齿轮造成的格宽抖动影响。
    scale = 612 / img.shape[1]
    gray = cv.resize(
        cv.cvtColor(img, cv.COLOR_BGR2GRAY),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv.INTER_AREA,
    )
    h, w = gray.shape
    a, x, y = match(gray[3 * h // 4 :], "dismiss")
    b, _, _ = match(gray[h // 2 : 3 * h // 4], "sale")
    if scores is not None:
        scores.update(dismiss=a, sale=b)
    # 视频中关闭提示可能轻微模糊，仅在售价栏高度匹配时允许临界读数。
    if ((a > 0.88 and b > 0.83) or (a > 0.87 and b > 0.92)) and abs(x - w / 2) < 30:
        # 点击关闭提示上方半格的空白区，横坐标固定居中，避免文字匹配抖动。
        return img.shape[1] // 2, round((y + 3 * h // 4 - 40) / scale)


MINE_NAMES = {2: "白银矿山", 5: "黄金矿山", 10: "钻石矿山", 50: "超级矿山"}
HIGH_MINE_MIN = 5
# 未收集完整标题的矿山，匹配标题后半段「矿山」及固定的「奖励×」。
ICONS["mine_suffix"] = ICONS["gold_title"][:, 63:]
ICONS["offer_reward"] = ICONS["gold_cost"][:, 116:186]


def cave_prompt(img):
    if img is None or img.shape[0] <= img.shape[1]:
        return None
    scale = 612 / img.shape[1]
    view = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY)
    go, x, y = match(gray, "silver_go")
    if go <= 0.9 or abs(x - 407) >= 14 or y < 480:
        return None
    green = cv.inRange(
        view[y - 18 : y + 18, x - 64 : x + 64], (0, 130, 55), (150, 255, 215)
    )
    if cv.countNonZero(green) <= 2200:
        return None
    point = round(x / scale), round(y / scale)
    for key, rate in (("silver", 2), ("gold", 5), ("super", 50)):
        score, tx, ty = match(gray, key + "_title")
        if score <= 0.90 or abs(tx - 306) >= 16:
            continue
        offer, ox, oy = match(gray, "silver_offer" if rate == 2 else key + "_cost")
        if (
            offer > 0.90 and abs(ox - tx) < 15 and abs(oy - ty - 380) < 24
            and abs(x - tx - 101) < 14 and abs(y - oy - 70) < 12
        ):
            return rate, point
        return None

    # 其他倍率按两组数字独立识别，消耗右对齐、奖励左对齐。
    title, tx, ty = match(gray, "mine_suffix")
    reward, rx, ry = match(gray, "offer_reward")
    if (
        title < 0.86 or reward < 0.90 or abs(tx - 337) >= 14
        or abs(rx - tx - 14) >= 12 or abs(ry - ty - 380) >= 24
        or abs(y - ry - 70) >= 12
    ):
        return None
    band = view[ry - 21 : ry + 21]
    red = cv.inRange(band[:, rx - 155 : rx - 50], (0, 0, 150), (110, 110, 255))
    yellow = cv.inRange(band[:, rx + 36 : rx + 119], (0, 155, 180), (160, 255, 255))
    # 数字左侧还应有红色「消耗×」，避免仅凭两组散落数字接受入口。
    if cv.countNonZero(red[:, :65]) < 240:
        return None
    cost = badge_number(cv.resize(red, None, fx=0.75, fy=0.75))
    bonus = badge_number(cv.resize(yellow, None, fx=0.75, fy=0.75))
    if cost is not None and cost >= HIGH_MINE_MIN and cost == bonus:
        return cost, point


def badge_number(mask):
    # 读取藏宝洞徽章和剩余深度里的彩色或白色数字，字体与库存数字不同，放宽误差阈值。
    parts = sorted(
        (x, y, w, h)
        for x, y, w, h, area in cv.connectedComponentsWithStats(mask)[2][1:]
        if 12 <= h <= 16 and 3 <= w <= 12 and area >= 15
    )
    if not 1 <= len(parts) <= 4:
        return None
    number = 0
    for x, y, w, h in parts:
        digit = cv.resize(mask[y : y + h, x : x + w], (18, 27))
        errors = np.mean(abs(DIGITS - digit), axis=(1, 2))
        first, second = errors.argsort()[:2]
        # 「1」字形窄，按宽高比判断，避免不同渲染尺寸下 1 的像素宽跨过固定阈值。
        if (
            errors[first] > 62
            or errors[second] - errors[first] < 4
            or (w * 2 <= h) != (first == 1)
        ):
            return None
        number = number * 10 + int(first)
    return number


def read_cave(norm, cx, cy):
    # 藏宝洞徽章位于黄线工具栏上方：红色「消耗×N」、黄色「奖励×N」，下方白字为剩余挖掘深度。
    region = norm[cy + 80 : cy + 150, cx - 140 : cx + 140]
    if region.shape[:2] != (70, 280):
        return None
    b, g, r = (region[..., i].astype(int) for i in range(3))
    red = ((r > 130) & (r > g + 50) & (r > b + 50)).astype(np.uint8) * 255
    yellow = ((r > 170) & (g > 140) & (b < 140) & (r - b > 80)).astype(np.uint8) * 255
    white = ((r > 200) & (g > 200) & (b > 200)).astype(np.uint8) * 255
    if cv.countNonZero(red[12:36, 30:136]) < 200 or cv.countNonZero(
        yellow[12:36, 160:256]
    ) < 200:
        return None
    cost = badge_number(red[10:38, 88:140])
    reward = badge_number(yellow[10:38, 210:262])
    if cost is None or cost != reward or cost < 2:
        raise ValueError("无法确认藏宝洞倍率")
    return cost, badge_number(white[38:64, 150:280])


def exit_prompt(img):
    # 藏宝洞退出确认框：警告文字、左取消右确认按钮同时匹配才点击确认。
    if img is None or img.shape[0] <= img.shape[1]:
        return None
    scale = 612 / img.shape[1]
    view = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY)
    warn, _, wy = match(gray, "exit_warn")
    confirm, x, y = match(gray, "exit_confirm")
    cancel, cx, cy = match(gray, "exit_cancel")
    if (
        warn > 0.8
        and confirm > 0.85
        and cancel > 0.85
        and abs(y - cy) < 12
        and 170 < x - cx < 240
        and 160 < y - wy < 230
    ):
        green = cv.inRange(
            view[y - 24 : y + 24, x - 70 : x + 70], (0, 130, 55), (150, 255, 215)
        )
        if cv.countNonZero(green) > 2200:
            return round(x / scale), round(y / scale)


def cave_return_point(img):
    # 藏宝洞底部导航栏的「返回」按钮。
    if img is None or img.shape[0] <= img.shape[1]:
        return None
    scale = 612 / img.shape[1]
    view = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    top = round(view.shape[0] * 0.85)
    score, x, y = match(cv.cvtColor(view[top:], cv.COLOR_BGR2GRAY), "cave_return")
    if score > 0.85:
        return round(x / scale), round((y + top) / scale)


def _depth_lines(img, w, h, y0=0):
    # 视频色度采样会降低黄线的蓝色分量。金色奖励粘连时，先剔除短色块再量线。
    def candidates(mask):
        return [
            (x, y, l, t)
            for x, y, l, t, _ in cv.connectedComponentsWithStats(mask)[2][1:]
            if l > w * 0.44 and l > 45 * t and y0 + y > h * 0.35
        ]

    for low, high in (
        ((45, 180, 215), (105, 245, 255)),
        ((0, 175, 205), (125, 255, 255)),
    ):
        mask = cv.inRange(img, low, high)
        lines = candidates(mask)
        if lines:
            return lines
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (w // 20 | 1, 1))
    return candidates(cv.morphologyEx(mask, cv.MORPH_OPEN, kernel))


def _line_roi(img, g):
    # 缓存几何只提供 ROI，黄线在局部重新测量；与整帧规则一致，偏差过大就整帧重扫。
    h, w = img.shape[:2]
    scale = g["scale"]
    x0 = max(0, int((g["cx"] - 250) / scale))
    x1 = min(w, int((g["cx"] + 250) / scale) + 1)
    y0 = max(0, int((g["cy"] - 14) / scale))
    y1 = min(h, int((g["cy"] + 15) / scale) + 1)
    roi = img[y0:y1, x0:x1]
    if not roi.size:
        raise _Fallback("line")
    lines = _depth_lines(roi, w, h, y0)
    if len(lines) != 1:
        raise _Fallback("line")
    x, y, l, t = map(int, lines[0])
    pitch = l / 5.96
    if abs(pitch - g["pitch"]) > g["pitch"] * 0.04:
        raise _Fallback("line")
    center = round(x0 + x + l / 2 - 0.035 * pitch)
    line = round(y0 + y + t / 2)
    if (
        abs(center - g["center"]) > g["pitch"] * 0.15
        or abs(line - g["line"]) > g["pitch"] * 0.05
    ):
        raise _Fallback("line")
    return pitch, center, line


def _match_header(gray, cx, hx, hy):
    x0, y0 = max(0, hx - 50), max(0, hy - 50)
    roi = gray[y0 : hy + 51, x0 : hx + 51]
    if not roi.size:
        raise _Fallback("header")
    score, x, y = match(roi, "header")
    x, y = x + x0, y + y0
    if score < 0.78 or abs(x - cx - 60) > 18 or abs(x - hx) > 8 or abs(y - hy) > 8:
        raise _Fallback("header")
    return x, y


def _match_tools(gray, cx, tools):
    found = {}
    for name, dx in (("drill", -134), ("bomb", 124)):
        tx, ty = tools[name]
        x0, y0 = max(0, tx - 60), max(0, ty - 50)
        roi = gray[y0 : ty + 51, x0 : tx + 61]
        if not roi.size:
            raise _Fallback("tools")
        score, x, y = match(roi, name)
        x, y = x + x0, y + y0
        if (
            score < 0.74
            or abs(x - cx - dx) > 15
            or abs(x - tx) > 8
            or abs(y - ty) > 8
        ):
            raise _Fallback("tools")
        found[name] = (x, y)
    found["pick"] = (cx, found["drill"][1] + 8)
    return found, found["drill"][1] + 8


def _tool_state(norm, cx, tools, ty):
    active = []
    for k in ("drill", "bomb", "pick"):
        tx, _ = tools[k]
        patch = norm[ty - 30 : ty + 30, tx - 33 : tx + 33]
        if np.mean(cv.inRange(patch, (0, 105, 135), (85, 255, 255))) > 50:
            active.append(k)
    if len(active) != 1:
        raise ValueError("无法确定当前道具")
    return active[0]


def _alarm(norm, cx, cy, hy):
    # 红灯只提示附近有宝物，不参与棋盘稳定性判断，也不推断特定格子。
    lamp = norm[hy + 63 : hy + 110, cx + 222 : cx + 268]
    return cv.countNonZero(cv.inRange(lamp, (0, 0, 175), (105, 108, 255))) > 80


def _cave_colors(mine):
    purple = cv.inRange(mine, (170, 65, 115), (255, 185, 225))
    if cv.countNonZero(purple) <= 140:
        return False
    blue = cv.inRange(mine, (200, 190, 45), (255, 255, 150))
    if cv.countNonZero(blue) <= 90:
        return False
    # 洞口的蓝紫色相邻。只统计蓝色周围 10 像素内的紫色，排除散落的奖励宝石。
    nearby = cv.dilate(blue, np.ones((21, 21), np.uint8))
    return cv.countNonZero(purple & nearby) > 140


def _cave_state(norm, gray, cx, cy):
    cave = read_cave(norm, cx, cy)
    if cave:
        return cave
    if match(gray[cy + 82 : cy + 140], "silver_mode")[0] > 0.85:
        return 2, None
    return 1, None


def read_toolbar_picks(norm, point):
    # 仅供滚屏复核，不替代顶部库存。普通镐耗尽时按钮可能显示缩写的金镐数量。
    x, y = point
    return read_inventory_number(norm[y + 6 : y + 41, x + 22 : x + 76])


def _inventory(img, norm, hx, hy, tools, bomb_point, pitch):
    dx, dy = tools["drill"]
    return (
        read_number(norm[hy - 16 : hy + 16, hx - 291 : hx - 198], capacity=True),
        read_inventory_number(norm[hy - 16 : hy + 16, hx - 137 : hx - 44]),
        read_inventory_number(norm[dy + 10 : dy + 38, dx - 10 : dx + 32]),
        read_bombs(img, bomb_point, pitch),
    )


def _tile_same(a, b):
    if a.shape != b.shape:
        return False
    return cv.norm(a, b, cv.NORM_INF) <= 4


def _tile_moved(tile, old, near_lamp=False):
    # 安静判定只看格子中央；右上格右侧会被警报灯闪烁光晕盖到，只比较更窄的左侧。
    cols = slice(14, 32) if near_lamp else slice(14, 66)
    inner = cv.absdiff(tile[14:66, cols], old[14:66, cols]).max(axis=2)
    return int((inner > 30).sum()) > 8


class _Fallback(Exception):
    # 增量识别局部校验未通过的原因，用于日志统计与后续优化。
    pass


def _band_orig(hy, cy, cx, scale, h, w):
    # 帧差只比较识别会用到的竖向条带（顶部图标、棋盘、工具栏），不算上下其他界面。
    return (
        max(0, int((hy - 50) / scale)),
        min(h, int((cy + 238) / scale) + 1),
        max(0, int((cx - 270) / scale)),
        min(w, int((cx + 290) / scale) + 1),
    )


def _decor_boxes(g):
    # 两侧齿轮只遮到矿区外沿，保留边列图案，防止矿工移开后继续复用遮挡帧。
    cx, cy, hy = g["cx"], g["cy"], g["hy"]
    return [
        (cx - 300, cy - 60, cx - 239, cy + 115),
        (cx - 280, cy + 115, cx - 200, cy + 210),
        (cx + 239, cy - 60, cx + 300, cy + 115),
        (cx + 175, cy + 115, cx + 300, cy + 225),
        (cx + 205, hy + 40, cx + 300, hy + 130),
        (cx - 215, hy + 18, cx - 140, hy + 42),
        (cx - 280, hy - 55, cx + 300, hy - 42),
        (cx - 280, cy + 74, cx + 300, cy + 84),
        (cx - 280, cy + 216, cx + 300, cy + 235),
    ]


def _small_band(img, geom):
    oy0, oy1, ox0, ox1 = geom["band_orig"]
    crop = img[oy0:oy1, ox0:ox1]
    small = cv.resize(
        crop,
        (max(1, (ox1 - ox0) // 2), max(1, (oy1 - oy0) // 2)),
        interpolation=cv.INTER_AREA,
    )
    h, w = small.shape[:2]
    sc = geom["scale"]
    for x0, y0, x1, y1 in _decor_boxes(geom):
        sx0 = max(0, int((x0 / sc - ox0) / 2) - 2)
        sy0 = max(0, int((y0 / sc - oy0) / 2) - 2)
        sx1 = min(w, int((x1 / sc - ox0) / 2) + 3)
        sy1 = min(h, int((y1 / sc - oy0) / 2) + 3)
        if sx1 > sx0 and sy1 > sy0:
            small[sy0:sy1, sx0:sx1] = 0
    return small


def copy_board(b):
    # 调用方会改写 alarm 或把库存置空，返回副本避免污染识别缓存。
    return replace(b, cells=dict(b.cells), hard=set(b.hard))


FAST_DIFF_TOLERANCE = 48  # 半分辨率条带内允许的抖动像素数，空帧粒子/闪光残留远小于真实变化


class Tracker:
    """ROI + 帧差增量识别：画面未变直接复用，变化时只重识别变化格与工具栏，校验失败回退整帧扫描。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.geom = None
        self.board = None
        self.raw_cells = {}
        self.raw_hard = set()
        self.small = None
        self.mode = "full"
        self.last_ms = 0.0
        self.changed_tiles = 0
        self.stats = {"full": 0, "diff": 0, "cached": 0}
        self.mode_ms = {"full": 0.0, "diff": 0.0, "cached": 0.0}
        self.fallbacks = {}

    def _done(self, mode, started):
        self.mode = mode
        self.last_ms = (monotonic() - started) * 1000
        self.stats[mode] += 1
        self.mode_ms[mode] += self.last_ms
        return mode

    def summary(self):
        return {
            "modes": dict(self.stats),
            "avg_ms": {
                k: round(self.mode_ms[k] / n, 1)
                for k, n in self.stats.items()
                if n
            },
            "fallbacks": dict(self.fallbacks),
        }

    def scan(self, img):
        started = monotonic()
        if (
            self.geom is not None
            and img is not None
            and getattr(img, "shape", None) == self.geom["shape"]
        ):
            small = _small_band(img, self.geom)
            if (
                self.small is not None
                and self.small.shape == small.shape
                and cv.countNonZero(cv.inRange(cv.absdiff(self.small, small), (0,) * 3, (24,) * 3))
                >= small.shape[0] * small.shape[1] - FAST_DIFF_TOLERANCE
            ):
                self._done("cached", started)
                self.changed_tiles = 0
                self.small = small
                return copy_board(self.board)
            try:
                board, raw_cells, raw_hard, norm, changed = self._incremental(img)
            except _Fallback as exc:
                reason = str(exc) or "other"
                self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1
            else:
                self._done("diff", started)
                self.changed_tiles = changed
                self.board = board
                self.raw_cells = raw_cells
                self.raw_hard = raw_hard
                self.geom["norm"] = norm
                self.small = small
                return copy_board(board)
        board, geom, raw_cells, raw_hard = _scan_full(img)
        self._done("full", started)
        self.changed_tiles = 0
        self.geom = geom
        self.board = board
        self.raw_cells = raw_cells
        self.raw_hard = raw_hard
        self.small = _small_band(img, geom)
        return copy_board(board)

    def _incremental(self, img):
        g = self.geom
        # 黄线只做位置校验；缩放沿用缓存几何，避免齿轮抖动造成归一化图尺寸和格子对齐每帧漂移。
        _line_roi(img, g)
        pitch, center, line = g["pitch"], g["center"], g["line"]
        scale = g["scale"]
        cx, cy = g["cx"], g["cy"]
        norm = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        hx, hy = g["hx"], g["hy"]
        tools = dict(g["tools"])
        gray = cv.cvtColor(norm, cv.COLOR_BGR2GRAY)
        hx, hy = _match_header(gray, cx, hx, hy)
        tools, ty = _match_tools(gray, cx, tools)
        rows = (cy - hy - 24) // 80
        if not 3 <= rows <= 14 or rows != g["rows"]:
            raise _Fallback("rows")
        active = _tool_state(norm, cx, tools, ty)
        multiplier, cave_depth = _cave_state(norm, gray, cx, cy)
        prev = g["norm"]
        if prev.shape != norm.shape:
            raise _Fallback("shape")
        alarm = _alarm(norm, cx, cy, hy)
        mine = norm[cy - rows * 80 : cy + 80, cx - 240 : cx + 240]
        treasure = find_treasure(mine, rows) if alarm else None
        if not treasure and _cave_colors(mine):
            raise CaveHint(mine)
        covered = _treasure_cells(treasure)
        cells, hard = {}, set()
        changed = 0
        for r in range(-rows, 1):
            for c in range(6):
                a, b = cx + (c - 3) * 80, cy + r * 80
                tile = norm[b : b + 80, a : a + 80]
                old = prev[b : b + 80, a : a + 80]
                if _tile_moved(tile, old, near_lamp=r == -rows and c == 5):
                    changed += 1
                # 矿框内仍统计动画变化，但不缓存被遮挡的格子，露出后必须重新识别。
                if (r, c) in covered:
                    continue
                if (r, c) in self.raw_cells and _tile_same(tile, old):
                    v = self.raw_cells[r, c]
                    cells[r, c] = v
                    if (r, c) in self.raw_hard:
                        hard.add((r, c))
                    continue
                v = classify(
                    tile,
                    near_lamp=r == -rows and c == 5,
                    near_depth=(r, c) == (-1, 0),
                    multiplier=multiplier,
                )
                cells[r, c] = v
                if v in "PpWwAaJjXx":
                    blue, _, red = np.median(
                        norm[b + 10 : b + 70 : 3, a + 10 : a + 70 : 3], axis=(0, 1)
                    )
                    if abs(red - blue) < 10 and blue > 30:
                        hard.add((r, c))
        raw_cells, raw_hard = cells, set(hard)
        cells = raw_cells | covered
        points = {
            k: (round(x / scale), round(y / scale)) for k, (x, y) in tools.items()
        }
        picks, gold, drills, bombs = _inventory(
            img, norm, hx, hy, tools, points["bomb"], pitch
        )
        board = Board(
            cells,
            active,
            points,
            center,
            line,
            pitch,
            bombs,
            set(raw_hard),
            alarm,
            treasure,
            picks,
            gold,
            drills,
            multiplier=multiplier,
            cave_depth=cave_depth,
            toolbar_picks=read_toolbar_picks(norm, tools["pick"]) if active == "pick" else None,
        )
        self.geom.update(
            {
                "pitch": pitch,
                "center": center,
                "line": line,
                "scale": scale,
                "cx": cx,
                "cy": cy,
                "hx": hx,
                "hy": hy,
                "tools": tools,
                "ty": ty,
                "points": points,
                "norm": norm,
                "band_orig": _band_orig(
                    hy, cy, cx, scale, img.shape[0], img.shape[1]
                ),
            }
        )
        return board, raw_cells, raw_hard, norm, changed


def _scan_full(img):
    if img is None or img.shape[0] <= img.shape[1]:
        raise ValueError("需要竖屏截图")
    h, w = img.shape[:2]
    lines = _depth_lines(img, w, h)
    if len(lines) != 1:
        raise ValueError("未定位到唯一深度线")
    x, y, l, t = map(int, lines[0])
    # 黄线端点略有内缩。归一化到每格 80 像素，保留原图坐标供点击。
    pitch = l / 5.96
    center, line = round(x + l / 2 - 0.035 * pitch), round(y + t / 2)
    scale = 80 / pitch
    norm = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    cx, cy = round(center * scale), round(line * scale)
    if cx < 240 or cx + 240 > norm.shape[1] or cy < 240 or cy + 215 > len(norm):
        raise ValueError("矿区超出屏幕")
    gray = cv.cvtColor(norm, cv.COLOR_BGR2GRAY)
    score, hx, hy = match(gray[:cy], "header")
    if score < 0.78 or abs(hx - cx - 60) > 18:
        raise ValueError("未识别矿区顶部紫晶图标")
    tools = {}
    for name, dx in [("drill", -134), ("bomb", 124)]:
        score, tx, ty = match(gray[cy + 90 : cy + 215], name)
        if score < 0.74 or abs(tx - cx - dx) > 15:
            raise ValueError("工具栏不匹配 " + name)
        tools[name] = (tx, ty + cy + 90)
    ty = tools["drill"][1] + 8
    tools["pick"] = (cx, ty)
    active = _tool_state(norm, cx, tools, ty)
    rows = (cy - hy - 24) // 80
    if not 3 <= rows <= 14:
        raise ValueError("可见行数异常")
    alarm = _alarm(norm, cx, cy, hy)
    mine = norm[cy - rows * 80 : cy + 80, cx - 240 : cx + 240]
    treasure = find_treasure(mine, rows) if alarm else None
    if not treasure and _cave_colors(mine):
        raise CaveHint(mine)
    multiplier, cave_depth = _cave_state(norm, gray, cx, cy)
    covered = _treasure_cells(treasure)
    raw_cells, raw_hard = {}, set()
    for r in range(-rows, 1):
        for c in range(6):
            if (r, c) in covered:
                continue
            a, b = cx + (c - 3) * 80, cy + r * 80
            v = classify(
                norm[b : b + 80, a : a + 80],
                near_lamp=r == -rows and c == 5,
                near_depth=(r, c) == (-1, 0),
                multiplier=multiplier,
            )
            raw_cells[r, c] = v
            # 资源图案会覆盖材质编码，保留未开裂矿石的水泥底色用于估算成本。
            if v in "PpWwAaJjXx":
                blue, _, red = np.median(
                    norm[b + 10 : b + 70 : 3, a + 10 : a + 70 : 3], axis=(0, 1)
                )
                if abs(red - blue) < 10 and blue > 30:
                    raw_hard.add((r, c))
    cells = raw_cells | covered
    points = {k: (round(x / scale), round(y / scale)) for k, (x, y) in tools.items()}
    picks, gold, drills, bombs = _inventory(
        img, norm, hx, hy, tools, points["bomb"], pitch
    )
    board = Board(
        cells,
        active,
        points,
        center,
        line,
        pitch,
        bombs,
        raw_hard,
        alarm,
        treasure,
        picks,
        gold,
        drills,
        multiplier=multiplier,
        cave_depth=cave_depth,
        toolbar_picks=read_toolbar_picks(norm, tools["pick"]) if active == "pick" else None,
    )
    geom = {
        "shape": img.shape,
        "pitch": pitch,
        "center": center,
        "line": line,
        "scale": scale,
        "cx": cx,
        "cy": cy,
        "hx": hx,
        "hy": hy,
        "rows": rows,
        "tools": tools,
        "ty": ty,
        "points": points,
        "norm": norm,
        "band_orig": _band_orig(hy, cy, cx, scale, h, w),
    }
    return board, geom, raw_cells, raw_hard


def scan(img):
    return _scan_full(img)[0]


def same_view(a, b, ignore_progress=False):
    # 黄线两端齿轮转动会改变色带长度，允许小幅定位误差。
    ta, tb = a.treasure, b.treasure
    if ignore_progress and ta and tb:
        # 视频压缩会改变红条边缘宽度，校验坐标时只比对宝石矿框的位置和尺寸。
        ta, tb = ta[:3], tb[:3]
    return (
        a.multiplier == b.multiplier
        and ta == tb
        and a.cells == b.cells
        and abs(a.pitch - b.pitch) < a.pitch * 0.04
        and abs(a.center - b.center) < a.pitch * 0.15
        and abs(a.line - b.line) < a.pitch * 0.05
        and all(
            abs(i - j) < a.pitch * 0.15
            for k in a.tools
            for i, j in zip(a.tools[k], b.tools[k])
        )
    )


SPECIAL = ("drill", "bomb")


def coverage(cells, name, pos):
    r, c = pos
    if name == "pick":
        return [pos]
    if name == "drill":
        # 钻头清整列（可见顶行到底行），并清底行（第 0 行）左右各一格。
        return [
            s
            for s in cells
            if s[1] == c or (s[0] == 0 and abs(s[1] - c) == 1)
        ]
    return [s for s in cells if abs(s[0] - r) + abs(s[1] - c) <= 2]


def blast_cleared(before, after, pos):
    area = coverage(before.cells, "bomb", pos)
    # 矿工举炸药时会遮住图标。未触及黄线下方时，原紫晶位置应已清空。
    if pos[0] < -2:
        crystals = [s for s in area if before.cells[s] in "PpV"]
        return bool(crystals) and all(
            after.cells.get(s) in (".", "_") for s in crystals
        )
    obstacles = [p for p in area if before.cells[p] not in ".?_"]
    if sum(after.cells.get(p) in (".", "_") for p in obstacles) >= 2:
        return True

    # 底行爆炸实测可上移四行，原坐标已被新土填满。必须同时核对扣药、移位后的空格和框外地形。
    if before.selected != "bomb" or not confirmed_cost(before, after):
        return False
    for shift in range(1, 5):
        visible = [(r - shift, c) for r, c in obstacles if (r - shift, c) in after.cells]
        if len(visible) < 2 or not all(after.cells[p] in (".", "_") for p in visible):
            continue
        anchors = [
            (value, after.cells[r - shift, c])
            for (r, c), value in before.cells.items()
            if (r, c) not in area and value != "?" and (r - shift, c) in after.cells
        ]
        # 滚屏会点亮暗格，比较材质时忽略大小写。
        if len(anchors) < 6 or sum(a not in "._" for a, _ in anchors) < 2:
            continue
        if sum(a.upper() == b.upper() for a, b in anchors) >= 0.9 * len(anchors):
            return True
    return False


def pick_cost(board, targets):
    # 只计算目标矿石及必要开路成本。相连矿石可以逐个点亮，共用入口只计一次。
    cells = board.cells
    remaining = set(targets)
    cost = sum(1 + (p in board.hard) for p in remaining)
    entrances = {}
    groups = 0
    while remaining:
        todo = [remaining.pop()]
        lit = False
        border = set()
        while todo:
            r, c = todo.pop()
            lit |= cells[r, c].isupper()
            for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if p in remaining:
                    remaining.remove(p)
                    todo.append(p)
                elif p in cells and p not in targets:
                    border.add(p)
        if not lit and border:
            for p in border:
                entrances[p] = entrances.get(p, 0) | (1 << groups)
            groups += 1
    # 取覆盖所有暗矿组的最低入口成本，未知格和回收镐按零计，避免高估。
    best = {0: 0}
    for p, mask in entrances.items():
        v = cells[p]
        price = 0 if v in ".?_Kk" else 2 if v in "CcHh" or p in board.hard else 1
        for seen, total in list(best.items()):
            best[seen | mask] = min(best.get(seen | mask, 999), total + price)
    return cost + best[(1 << groups) - 1]


def access_path(board, target, *, one_pick=None):
    cells = board.cells
    # 从暗矿反向找可点击的入口。暗格只参与估算，实际只点已亮的第一格。
    if cells[target].isupper():
        return 0, target
    # 暗紫晶附近的白石本来就要采。多看最多两镐的路线，比较其中纯开路的消耗。
    purple = cells[target] == "p"
    queue = [(0, 0, target)]
    entries = []
    seen = set()
    while queue:
        cost, waste, pos = heapq.heappop(queue)
        if entries and cost > entries[0][0] + (2 if purple else 0):
            break
        if pos in seen:
            continue
        seen.add(pos)
        if cells[pos].isupper():
            entries.append((cost, pos, waste))
            # 复用开路搜索，按入口汇总能一镐点亮的资源。seen 保证同一目标只计一次。
            if one_pick is not None and cost == 1 and cells[pos] in "YXWS" and cells[target] in "wk":
                one_pick.setdefault(pos, []).append(cells[target])
            continue
        r, c = pos
        for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            v = cells.get(q)
            if not v or v == "?" or q in seen:
                continue
            # 已知空格（含暗影空格）会透光，可作为零成本通道连接亮格；未知格不参与。
            if v in "._":
                price = 0
            else:
                price = 2 if v in "CcHh" or q in board.hard else 1
            extra = 0 if v in "WwSKkAaJjFG" else price
            heapq.heappush(queue, (cost + price, waste + extra, q))
    if len(entries) < 2:
        return entries[0][:2] if entries else None

    # 只有从已点亮的资源开始且能减少纯开路消耗，才允许推迟拿紫晶。
    shortest = entries[0][0]
    entries = [
        item for item in entries
        if item[0] == shortest or cells[item[1]] in "WSKAJFG"
    ]
    top = min(r for r, c in cells)
    at_risk = any(r <= top + 2 and v in "PpVWKSwkAaJjFG" for (r, c), v in cells.items())

    def rank(item):
        cost, entry, waste = item
        r, c = entry
        adjacent = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        around = [cells.get(p) for p in adjacent if p != target]
        bonus = {"p": 4, "k": 2, "w": 1, "a": 3, "j": 3}
        gain = sum(bonus.get(v, 0) for v in around)
        gain += {"A": 4, "F": 4, "G": 4, "J": 4, "K": 3, "W": 2, "S": 2, "X": 1, "Z": 1, "B": 1}.get(cells[entry], 0)
        # 两镐到暗紫晶时，比较第二块黄土能顺带点亮的资源。只用于同成本、同首镐收益的路线。
        next_gain = 0
        if purple and cost == 2 and cells[entry] == "Y":
            for y, x in adjacent:
                if cells.get((y, x)) != "y" or abs(y - target[0]) + abs(x - target[1]) != 1:
                    continue
                extra = sum(
                    bonus.get(cells.get(p), 0)
                    for p in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
                    if p != target
                )
                next_gain = max(next_gain, extra)
        # 只有与目标同排且相邻的入口才算正左右两侧；远处同排入口优先避开滚屏（如下方第 0 行）。
        side = r == target[0] and abs(c - target[1]) == 1
        # 紫晶先比较纯开路消耗。若采资源会滚屏，由 decision 先抢救顶部资源，
        # 避免先挖一格无收益黄土，下一步才去抢救同一批资源。
        return (
            -waste if purple else 0,
            not (at_risk and scroll_risk(cells, "pick", entry)),
            -cost,
            gain,
            next_gain,
            side,
            not scroll_risk(cells, "pick", entry),
            r < target[0],
        )

    return max(entries, key=rank)[:2]


def scroll_risk(cells, tool, pos):
    # 黄线上一行也可能连通下方的暗空洞，实测会一次上移两行。
    r, c = pos
    return (
        tool == "drill"
        or (tool == "bomb" and r >= -2)
        or r == 0
        or (
            r == -1
            and any(cells.get((0, j)) in (".", "?", "_") for j in (c - 1, c, c + 1))
        )
    )


def cleared_after_scroll(previous, board, target):
    # 黄线上方挖通暗空格后，新土可能补到原坐标。用重叠行核实位移，避免把局部闪动当滚屏。
    r, c = target
    # 顶部库存刷新与实际扣镐不同步时，前后读数可能持平。仅接受工具栏从多一把降至与顶部一致。
    toolbar_paid = (
        previous.selected == board.selected == "pick"
        and previous.multiplier == board.multiplier == 1
        and previous.picks is not None and previous.picks > 0
        and previous.picks == board.picks == board.toolbar_picks
        and previous.toolbar_picks == previous.picks + 1
        and previous.gold is not None and previous.gold == board.gold
    )
    if r >= 0 or not (confirmed_cost(previous, board) or toolbar_paid):
        return False
    for shift in (1, 2, 3):
        if board.cells.get((r - shift, c)) not in (".", "_"):
            continue
        matches = moved = total = 0
        for (row, col), value in previous.cells.items():
            dest = (row - shift, col)
            if dest not in board.cells or value == "?":
                continue
            total += 1
            if value.upper() == board.cells[dest].upper():
                matches += 1
                if value.upper() != previous.cells.get(dest, "?").upper():
                    moved += 1
        if moved >= 4 and matches >= 0.8 * total:
            return True
    return False


def tool_costs(board):
    # 按库存比例调整门槛。钻头沿用平方根平滑，炸药以每 8 把等效镐为一档，库存少时收紧。
    if None in (board.picks, board.gold, board.drills, board.bombs):
        return 3, 8
    picks = board.picks + board.gold
    drill = round(((picks + 8 * board.bombs) / (2 * max(1, board.drills))) ** 0.5)
    bomb = round((picks + 4 * board.drills) / (8 * max(1, board.bombs)))
    return max(2, min(8, drill)), max(5, min(14, bomb))


def verify_inventory(first, last):
    # 动画或计时恢复时数字可能变动，不把两次不同读数用于库存估价。
    for key in ("picks", "gold", "drills", "bombs", "toolbar_picks"):
        if getattr(first, key) != getattr(last, key):
            setattr(last, key, None)


def stock(board):
    return {k: getattr(board, k) for k in ("picks", "gold", "drills", "bombs")}


def confirmed_cost(previous, board):
    # 普通镐不足一次倍率消耗时可能整笔扣金镐；回收亮镐头会同时增加普通镐，仍须金镐恰好扣除。
    key = {"pick": "picks", "drill": "drills", "bomb": "bombs"}[previous.selected]
    if key == "picks" and previous.picks is not None and previous.picks < previous.multiplier:
        if board.picks != previous.picks and (
            board.picks is None or board.picks < previous.picks
        ):
            return False
        key = "gold"
    before, after = getattr(previous, key), getattr(board, key)
    return before is not None and after is not None and before - after == previous.multiplier


def direct_cave_target(board):
    # 倍率矿山先采已裂和完整亮紫晶，再回收一镐可取的亮黄土镐头。
    return max(
        (p for p, v in board.cells.items() if v in ("P", "V", "K")),
        key=lambda p: (board.cells[p] != "K", board.cells[p] == "V", p not in board.hard, -p[0]),
        default=None,
    )


def drill_threshold(cost, purple):
    # 库存充足时仍保留最低收益，单紫晶搭配白石比多紫晶多要求一镐。
    return max(4, cost) + (purple == 1)


def decision(board, special=SPECIAL):
    if board.multiplier >= HIGH_MINE_MIN or (
        board.silver and not board.treasure and "K" in board.cells.values()
    ):
        pos = direct_cave_target(board)
        if pos is None:
            raise ValueError(f"{MINE_NAMES.get(board.multiplier, '高倍率矿山')}没有可直接采集的紫晶或黄土镐头，应退出")
        if board.cells[pos] == "K":
            return 55, "pick", pos, f"回收亮黄土镐头，消耗 ×{board.multiplier}"
        reason = "补一镐采集已裂紫晶" if board.cells[pos] == "V" else "直接采集紫晶"
        return 125, "pick", pos, reason
    if board.treasure:
        r, c, size, progress = board.treasure
        threshold = 200 / TREASURE_DURABILITY[size]
        drop = board.treasure_drop or threshold
        hits = max(1, round((progress - threshold) / drop))
        reason = (
            f"开采{size}×{size}宝石矿，剩 {progress}%，约 {hits} 镐露出奖励（未计升级）"
            if progress
            else f"采集{size}×{size}宝石"
        )
        return 300, "pick", (r + 1, c + size - 2), reason
    # 藏宝洞内无法使用炸药和钻头，即使界面开关打开也只能用镐头。
    if board.multiplier > 1:
        special = ()
    cells = board.cells
    choices = []
    drill_cost, bomb_cost = tool_costs(board)
    special = tuple(
        name for name in special if (board.drills if name == "drill" else board.bombs)
    )
    # 临近顶部的资源在下一次滚动中可能移出屏幕；顶部三行先收掉再挖下方。
    top = min(r for r, c in cells) if cells else 0
    top_limit = top + 2
    rescue = []
    purple_routes = {}
    one_pick = {}
    for (r, c), v in cells.items():
        if v in "PpVWKSwkAaJjFG" and not (board.silver and v == "k"):
            target = (r, c)
            route = access_path(board, target, one_pick=one_pick)
            if route:
                cost, entry = route
                purple = v in "PpV"
                risk = 120 if purple and r <= top_limit else 0
                # 顶部白石若因即将滚屏丢失，允许最多 3 镐开路抢救；平时仍只走一镐入口。
                rescue_limit = 3 if v in "WwS" else 1
                # 顶部暗镐和白石相邻时，共用开路成本，允许在普通推进前提前两镐抢救。
                if v == "k" and r <= top_limit and cost == 2 and any(
                    cells.get(p) == "w" for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                ):
                    rescue_limit = 2
                if purple or cost <= rescue_limit:
                    pickup = PICKUPS.get(v.upper())
                    resource = pickup or ("紫晶" if purple else "镐头" if v in "Kk" else "白石")
                    side = ""
                    if entry[0] == r and abs(entry[1] - c) == 1:
                        side = "左侧" if entry[1] < c else "右侧"
                    if v == "p" and cost == 1:
                        choices.append(
                            (
                                94 - 4 * r + risk,
                                "pick",
                                entry,
                                f"从第 {c + 1} 列暗紫晶{side}开路"
                                if side
                                else f"为第 {c + 1} 列暗紫晶开路",
                            )
                        )
                    elif v == "p" and cost >= 2:
                        purple_routes[target] = entry
                        # 入口是亮镐头时至少回收一镐，按净消耗比较不同紫晶的路线。
                        refund = cells[entry] == "K"
                        bonus = "，先回收镐头" if refund else ""
                        if cells[entry] in "WS":
                            bonus = "，先采白石"
                        net = cost + (target in board.hard) - refund
                        choices.append(
                            (
                                84 - 4 * r - 5 * net + risk,
                                "pick",
                                entry,
                                f"为第 {c + 1} 列暗紫晶开路，预计需 {cost} 镐{bonus}",
                            )
                        )
                    elif pickup and v.islower() and cost == 1:
                        choices.append((48 - r, "pick", entry, f"一镐开路点亮第 {c + 1} 列{pickup}"))
                    elif v in "wk" and cost == 1:
                        choices.append(
                            (
                                10 - r - 8 * (target in board.hard),
                                "pick",
                                entry,
                                f"{side}一镐开路点亮第 {c + 1} 列{resource}",
                            )
                        )
                    # 炸药触底可能卷走第四行，仅为这一行已点亮的资源保留抢救候选。
                    if (r <= top_limit or (r == top_limit + 1 and cost == 0)) and not scroll_risk(
                        cells, "pick", entry
                    ):
                        priority = (
                            (100 if purple else 60 if pickup else 40 if v in "Kk" else 20) - r - 3 * cost
                        )
                        rescue.append((priority, entry, target, resource, cost))
        risk = 120 if r <= top_limit else 0
        hard = 8 if (r, c) in board.hard else 0
        if v == "V":
            choices.append((155 - r + risk, "pick", (r, c), "补一镐采集已裂紫晶"))
        elif v == "P":
            choices.append((125 - 4 * r + risk - hard, "pick", (r, c), "采集紫晶"))
        elif v in PICKUPS:
            reason = f"采集{PICKUPS[v]}补给"
            if v in CRACKED_PICKUPS:
                reason = "补一镐" + reason
            elif hard:
                reason += "（水泥底，需两镐）"
            choices.append((85 - 2 * r + risk - hard, "pick", (r, c), reason))
        elif v == "K":
            choices.append(
                (55 - 2 * r + risk, "pick", (r, c), "一镐回收 1 或 3 个镐头")
            )
        elif v == "S":
            choices.append((36 - r + risk, "pick", (r, c), "补一镐采集已裂白石"))
        elif v == "W":
            choices.append((20 - r + risk - hard, "pick", (r, c), "采集白石"))
        elif v == "B":
            # 顺手拿蓝水晶，不为它单独开路，也不计入特殊道具收益。
            choices.append((8, "pick", (r, c), "顺手采集蓝水晶"))
        elif v in ("Y", "X", "Z", "C", "H", "D"):
            # 宝箱仍可一镐开路。只顺手拿亮箱，不为暗箱绕路或提高特殊道具估值。
            if v in ("X", "Z"):
                choices.append(
                    (
                        9 - hard,
                        "pick",
                        (r, c),
                        "顺手采集宝箱" if v == "X" else "补一镐采集宝箱",
                    )
                )
            near_white = any(
                cells.get(p) == "w" for p in [(r + 1, c), (r, c + 1), (r, c - 1)]
            )
            # 底行同为一镐推进时，优先点亮通向暗资源的黄土，不穿过未知格或水泥。
            if r == 0 and v == "Y":
                for direction in (-1, 1):
                    col = c + direction
                    if cells.get((0, col)) != "y":
                        continue
                    while cells.get((0, col)) == "y":
                        col += direction
                    if cells.get((0, col)) in ("w", "k", "a", "j", "p"):
                        choices.append((1, "pick", (r, c), f"推进并向第 {col + 1} 列暗资源开路"))
                        break
            # 下方是暗空格时一镐即可连通；暗黄土需再挖一镐，同成本优先走土层。
            if r == -1 and v in ("Y", "D") and cells.get((0, c)) in ("_", "y"):
                gap = cells[0, c] == "_"
                choices.append(
                    (0 if gap else -2, "pick", (r, c), "挖通下方空格" if gap else "经黄土向下推进")
                )
            choices.append(
                (
                    5 * near_white - 10 * abs(r) - 3 * (v in "CH"),
                    "pick",
                    (r, c),
                    "靠近白石" if near_white else "推进矿区",
                )
            )
        elif v == ".":
            for name in special:
                area = coverage(cells, name, (r, c))
                purple = sum(cells[s] in "PpV" for s in area)
                white = sum(cells[s] in "WwS" for s in area)
                # 只计目标矿石和必要开路，不为纯白石、未知格或普通土层消耗特殊道具。
                if not purple or purple + white < 2:
                    continue
                if name == "drill":
                    required = drill_threshold(drill_cost, purple)
                else:
                    if purple == 1 and white < 2:
                        continue
                    required = bomb_cost
                targets = {s for s in area if cells[s] in "PpVWwS"}
                saved = pick_cost(board, targets)
                if saved < required:
                    continue
                # 比较实际可用落点，不能用另一列钻头的紫晶数量直接否决整片炸药收益。
                risk = 120 if any(s[0] <= top_limit for s in targets) else 0
                score = (
                    104 * purple
                    + 14 * white
                    + 5 * (saved - required)
                    - 16 * (name == "bomb")
                    - 8 * (r == 0)
                    + risk
                )
                reason = f"紫晶 {purple}、白石 {white}，预计省 {saved} 镐，门槛 {required} 镐"
                choices.append((score, name, (r, c), reason))
    for entry, resources in one_pick.items():
        if cells[entry] in "WS":
            if "k" in resources:
                choices.append((40 - entry[0], "pick", entry, "采集白石并点亮镐头"))
            continue
        if resources.count("w") >= 2:
            choices.append((16 - entry[0], "pick", entry, "一镐开路，预计点亮多块白石"))
        if "w" in resources and "k" in resources:
            choices.append((38 - entry[0], "pick", entry, "一镐开路，预计点亮白石和镐头"))
    if not choices:
        raise ValueError("没有可靠的可操作格")
    best = max(choices, key=lambda item: item[:3])
    _, tool, pos, _ = best
    # 为暗紫晶敲水泥前，检查同列是否能一镐腾出钻头落点。扣除开路成本后仍须达标。
    if tool == "pick" and cells[pos] == "C" and "drill" in special:
        area = coverage(cells, "drill", pos)
        targets = {p for p in area if cells[p] in "PpVWwS"}
        purple = sum(cells[p] in "PpV" for p in targets)
        openings = [p for p in area if p[0] < -1 and cells[p] in ("Y", "D")]
        if (
            openings and len(targets) >= 2
            and any(purple_routes.get(p) == pos for p in targets)
            and pick_cost(board, targets) - 1 >= drill_threshold(drill_cost, purple)
        ):
            best = best[0], "pick", min(openings), f"一镐腾出第 {pos[1] + 1} 列钻头落点，随后复查"
            pos = best[2]
    if scroll_risk(cells, tool, pos):
        covered = coverage(cells, tool, pos)
        pending = [
            item for item in rescue if item[2] not in covered
            and (item[2][0] <= top_limit or tool == "bomb")
            and (cells[item[2]] != "k" or item[4] <= 1 or best[0] <= 0)
        ]
        # 眼前有一镐可拿的紫晶时，不为开路超过一镐的白石/镐头推迟紫晶。
        if tool == "pick" and cells.get(pos) in "PpV":
            pending = [
                item
                for item in pending
                if cells[item[2]] in "PpV"
                or item[4] + 1 + (item[2] in board.hard) <= 2
            ]
        if pending:
            priority, entry, target, resource, _ = max(pending)
            # 抢救暗白石时，先收相邻亮白石也能开路。即使水泥底需两镐，
            # 两块白石共三镐仍优于挖黄土拿一块、再另花两镐收水泥白石。
            if cells[target] == "w" and cells[entry] in ("Y", "C", "H", "D"):
                r, c = target
                whites = [
                    p for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                    if cells.get(p) in ("W", "S") and not scroll_risk(cells, "pick", p)
                ]
                if whites:
                    entry = min(whites, key=lambda p: p in board.hard)
                    return priority, "pick", entry, "滚屏前采集白石并点亮相邻白石"
            action = "采集" if entry == target else "开路保住"
            return (
                priority,
                "pick",
                entry,
                f"滚屏前{action}第 {target[1] + 1} 列{resource}",
            )
        # 底行白石可能连续触发滚屏。仅在没有更高优先级抢救目标时顺手收顶部亮箱。
        if tool == "pick" and pos[0] == 0 and cells[pos] in ("W", "S"):
            chest = min(
                (p for p, v in cells.items() if v in ("X", "Z") and p[0] <= top_limit and p[0] < -1),
                default=None,
            )
            if chest is not None:
                return 9, "pick", chest, "滚屏前采集已点亮的宝箱"
    return best


def plan(board):
    return decision(board)[1:3]


# 返回普通矿山后系统超大钻头实测推进 6 米，不消耗道具；按普通挖掘折算约为 20 镐等效收益。
SYSTEM_DRILL_DEPTH = 6
CAVE_EXIT_VALUE = 20
CAVE_VALUE = {
    "A": 8, "F": 8, "a": 6, "J": 8, "G": 8, "j": 6,
    "P": 12,
    "V": 8,
    "p": 10,
    "W": 5,
    "S": 4,
    "w": 4,
    "K": 6,
    "k": 5,
    "B": 2,
    "b": 1,
}
RETURN_SETTLE = 4.8
NATIVE_RECHECK_AFTER = 1.8


def cave_exit(board, special=SPECIAL):
    # 倍率矿山中每一步行动前评估：洞内剩余收益低于系统超大钻头时主动返回。
    mult = board.multiplier
    if mult >= HIGH_MINE_MIN or (board.silver and "K" in board.cells.values()):
        if direct_cave_target(board) is None:
            return True, f"{MINE_NAMES.get(mult, '高倍率矿山')}没有可直接采集的紫晶或黄土镐头，返回普通矿山"
        if board.picks is not None and board.gold is not None and board.picks + board.gold < mult:
            return True, f"镐头不足 {mult}，返回普通矿山"
        return False, ""
    if mult <= 1 or board.treasure or board.alarm:
        return False, ""
    if board.cave_depth is not None and board.cave_depth <= SYSTEM_DRILL_DEPTH:
        return True, f"剩余挖掘深度 {board.cave_depth} 米，返回领取系统超大钻头"
    picks = None if None in (board.picks, board.gold) else board.picks + board.gold
    if picks is not None and picks < mult:
        return True, f"镐头不足一次 ×{mult} 挖掘，返回领取系统超大钻头"
    try:
        decision(board, special)
    except ValueError:
        return True, "洞内已没有可执行操作，返回领取系统超大钻头"
    value = mult * sum(CAVE_VALUE.get(v, 0) for v in board.cells.values())
    if value < CAVE_EXIT_VALUE:
        return True, "洞内可见资源收益低于系统超大钻头，返回普通矿山"
    return False, ""


def run(serial, steps, stop, report, special=SPECIAL, preview=None):
    history = History(steps)
    try:
        with ExitStack() as resources:
            completed = execute(serial, steps, stop, report, history, resources, special, preview)
    except InterruptedError:
        history.record("stop")
        raise
    except (OSError, subprocess.SubprocessError, ValueError, cv.error) as exc:
        # ADB 异常文本可能包含设备序列号。
        history.record(
            "error",
            error=type(exc).__name__,
            message=str(exc) if isinstance(exc, ValueError) else "请检查设备连接和截图",
        )
        raise
    history.record("finish", confirmed=completed)


def screenshot(adb, timeout=10):
    raw = subprocess.check_output(
        adb + ["exec-out", "screencap", "-p"], timeout=timeout
    )
    return cv.imdecode(np.frombuffer(raw, np.uint8), 1)


def execute(serial, steps, stop, report, history, resources, special, preview=None):
    adb = ["rtk", "proxy", "adb"] + (["-s", serial] if serial else [])
    tracker = Tracker()
    last_meta = {"mode": "full", "scan_ms": 0.0}
    resources.callback(lambda: history.record("tracker", **tracker.summary()))

    def scan_frame(img):
        board = tracker.scan(img)
        if preview is not None:
            preview(img, board)
        last_meta.update(
            mode=tracker.mode,
            scan_ms=round(tracker.last_ms, 1),
            changed_tiles=getattr(tracker, "changed_tiles", 0),
        )
        return board

    def wait(seconds=0):
        if stop.wait(seconds):
            raise InterruptedError("已停止")

    stream = None
    completed = 0

    def read_frame():
        nonlocal stream
        wait()
        img = stream.next(stop) if stream else None
        if stream and (img is None or img.shape != shape):
            # 视频中断或分辨率不匹配时，恢复原生截图，不沿用旧坐标。
            stream.close()
            stream = None
            history.record("fallback", reason="视频中断或尺寸变化")
            img = None
        if img is None:
            img = screenshot(adb)
        return img

    def enter_cave(rate, point):
        name = MINE_NAMES.get(rate, "矿山") + f" ×{rate}"
        if steps <= 0:
            raise ValueError(f"已识别{name}入口，只读预览不点击")
        # 视频偶有单帧漏识别。漏帧后重新累计两帧，倍率或位置变化时立即停止。
        seen = True
        for _ in range(5):
            wait(0.15)
            offer = cave_prompt(read_frame())
            if offer is None:
                seen = False
                continue
            if offer != (rate, point):
                raise ValueError(f"{name}入口已变化，未点击")
            if seen:
                break
            seen = True
        else:
            raise ValueError(f"{name}入口已变化，未点击")
        tap("silver" if rate == 2 else "cave", *point)
        # 入口消失后仍会短暂显示旧棋盘，必须看到与入口一致的倍率。
        deadline = monotonic() + 8
        for _ in range(32):
            wait(0.25)
            img = read_frame()
            try:
                board = scan_frame(img)
            except CaveHint:
                raise
            except ValueError:
                board = None
            if board and board.multiplier == rate:
                history.record("silver_entered" if rate == 2 else "cave_entered", multiplier=rate)
                return img, board, dict(last_meta)
            if monotonic() >= deadline:
                break
        raise ValueError(f"未确认{name}加载完成，未重复点击")

    def capture(deadline=0, cave_log=True, allow_reward=False, native=False):
        while True:
            if native:
                wait()
                img = screenshot(adb)
                if img is None or img.shape != shape:
                    raise ValueError("原生截图尺寸变化，已暂停")
            else:
                img = read_frame()
            try:
                if native:
                    started = monotonic()
                    board = scan(img)
                    last_meta.update(
                        mode="full",
                        scan_ms=round((monotonic() - started) * 1000, 1),
                        changed_tiles=0,
                    )
                    if preview is not None:
                        preview(img, board)
                else:
                    board = scan_frame(img)
                return img, board, dict(last_meta)
            except CaveHint as exc:
                if cave_log:
                    history.record("cave_hint", crop=history.save_crop(exc.region))
                raise
            except ValueError as exc:
                geometry_error = str(exc).startswith(
                    ("未定位到唯一深度线", "未识别矿区顶部", "工具栏不匹配")
                )
                if geometry_error:
                    offer = cave_prompt(img)
                    if offer:
                        return enter_cave(*offer)
                    point = reward_prompt(img)
                    if point:
                        if not allow_reward:
                            raise ValueError("检测到奖励弹窗，请手动关闭后继续") from exc
                        return img, None, point
                # 视频预留两秒给原生双帧，进度条延迟出现时原生截图可等到稳定时限。
                waiting_bar = str(exc).startswith("宝石矿边框已出现")
                # 只读预览无视频回退，首张截图较慢时也给深度线完整的复查时间。
                preview_line = steps == 0 and str(exc).startswith("未定位到唯一深度线")
                retry_until = deadline - 2
                if preview_line or (waiting_bar and (native or not stream)):
                    retry_until = deadline
                if monotonic() < retry_until and str(exc).startswith(
                    (
                        "未识别矿区顶部",
                        "未定位到唯一深度线",
                        "工具栏不匹配",
                        "无法确定当前道具",
                        "无法确认藏宝洞倍率",
                        "宝石矿边框已出现",
                        "附近有宝藏提示遮挡矿区",
                    )
                ):
                    wait(0.09)
                    continue
                if (
                    (geometry_error or waiting_bar or str(exc) == "无法确定当前道具")
                    and stream and not native and deadline
                ):
                    raise _Fallback(str(exc)) from exc
                report(img, None, None, None, completed)
                raise

    def tap(kind, x, y):
        wait()
        subprocess.run(
            adb + ["shell", "input", "tap", str(x), str(y)], check=True, timeout=8
        )
        history.record("tap", kind=kind, xy=[x, y])

    def dismiss_reward(previous):
        deadline = monotonic() + 5
        last_point = clean = evidence = None
        best = -1
        while monotonic() < deadline:
            wait(0.15)
            frame = read_frame()
            scores = {}
            point = reward_prompt(frame, scores=scores)
            if point and point == last_point:
                tap("dismiss", *point)
                wait(1.4)
                return
            last_point = point
            # 只留矿区或疑似奖励弹窗，不保存切到其他页面后的整屏。
            try:
                current = scan_frame(frame) if not point else None
            except ValueError:
                current = None
            confidence = max(scores.values())
            if confidence > best and (current is not None or confidence > 0.7):
                best = confidence
                evidence = frame, scores
            # 部分奖励直接到账。连续两帧确认已回到矿区且扣镐，仍由 stable 复查后再行动。
            if (
                current is not None
                and not current.treasure
                and not current.alarm
                and current.multiplier == previous.multiplier
                and current.selected == previous.selected
                and current.cells != previous.cells
                and confirmed_cost(previous, current)
            ):
                if clean and same_view(clean, current) and stock(clean) == stock(current):
                    history.record("reward_cleared", after=stock(current))
                    return
                clean = current
            else:
                clean = None
        if evidence:
            frame, scores = evidence
            top = max(0, round(previous.line - 3 * previous.pitch))
            bottom = round(previous.line + 4 * previous.pitch)
            history.record("reward_timeout", crop=history.save_crop(frame[top:bottom]), **scores)
        raise ValueError("未确认宝石奖励弹窗，已停止重复点击")

    def stable(
        stage,
        previous=None,
        expected=None,
        interval=0.09,
        target=None,
        blast=None,
        area=None,
    ):
        # 点击可能先收到缓存帧，只有连续两帧稳定且操作生效才允许下一次点击。
        started = monotonic()
        deadline = started + 5
        consistent = 0
        first = a = None
        seen_cave = False
        noted = False
        extra_inventory_frame = False
        video_inventory_retry = False
        native = False
        # 只允许刚发出挖矿点击后关闭一次奖励，露出的宝石堆由 dismiss_reward 单独处理。
        allow_reward = stage == "after" and not (previous.treasure and not previous.treasure[3])
        # 视频帧可以更快复查，但仍给动画保留原来的五秒超时。
        limit = 100 if stream else 33
        for index in range(limit):
            if a is not None:
                wait(interval if stream else 0)
            try:
                img, b, meta = capture(
                    deadline, cave_log=not seen_cave, allow_reward=allow_reward, native=native
                )
                if b is None:
                    point = meta
                    wait(0.12)
                    if reward_prompt(read_frame()) != point:
                        raise ValueError("奖励弹窗已变化，未点击关闭")
                    tap("dismiss", *point)
                    allow_reward = False
                    first = a = None
                    wait(1.4)
                    continue
            except _Fallback as exc:
                # 视频无法确认位置、道具或宝石矿进度时，仅对这一步用原生双帧复查，绝不重发挖矿点击。
                history.record("geometry_recheck", reason=str(exc))
                native = True
                first = a = None
                continue
            except CaveHint:
                # 采矿奖励飞溅也会出现类似洞口的紫/蓝配色；只读等待动画结束，绝不重发点击。
                seen_cave = True
                if index >= limit - 2 or monotonic() >= deadline:
                    raise
                first = a = None
                wait(0.45)
                continue
            if previous is not None and previous.silver and not b.silver:
                # 领取镐头的动画可能遮住倍率。视频漏读时切原生复查，不把单帧当成出洞。
                if stream and not native:
                    history.record("cave_recheck", multiplier=previous.multiplier)
                    native = True
                    first = a = None
                    continue
                if cave_return_point(img):
                    if monotonic() >= deadline or index >= limit - 2:
                        raise ValueError("仍在藏宝洞，未确认倍率，已停止重复点击")
                    first = a = None
                    wait(0.15)
                    continue
                # 只有连续两张原生截图均无返回按钮且普通棋盘一致，才判定为非程序触发的退出。
                if a is not None and not a.silver and same_view(a, b):
                    history.record("returned", before=stock(previous), after=stock(b))
                    raise ValueError("检测到已退出藏宝洞，已暂停，请确认矿区后继续")
            if a is None:
                consistent = 0
                first, a = img, b
                continue
            unchanged = previous is not None and b.cells == previous.cells
            # 点击未生效时个别无关格子的识别抖动不应被当成操作成功；
            # 但滚屏后同一位置可能换成同名格子，棋盘整体大幅变化时不能判为未生效。
            if (
                area is not None
                and previous is not None
                and not any(b.cells.get(p) != previous.cells.get(p) for p in area)
            ):
                changed = sum(
                    b.cells.get(p) != previous.cells.get(p)
                    for p in set(b.cells) | set(previous.cells)
                )
                if changed <= 2:
                    unchanged = True
            if previous is not None and previous.treasure:
                r, c, size, progress = previous.treasure
                if b.treasure:
                    br, bc, bsize, bprogress = b.treasure
                    if (br, bc, bsize) != (r, c, size):
                        # 宝石矿敲裂后会从 2×2 升级为 3×3/4×4 或随滚屏位移，只认棋盘确有变化。
                        unchanged = b.cells == previous.cells
                    elif progress:
                        # 升级不是必然的，可能停在任意尺寸直到敲完；单次敲击降幅约 3%~25%。
                        # 进度读数有 ±1% 抖动，下降至少 2 个百分点就算有效敲击。
                        unchanged = progress - bprogress < 2
                    else:
                        unchanged = True
                else:
                    unchanged = b.cells == previous.cells
            # 普通镐头在黄线上方挖完应露出空格或裂纹，矿工与金币会临时遮住它。
            if blast is not None:
                unchanged |= a.bombs != b.bombs or not blast_cleared(previous, b, blast)
            if target is not None and b.cells.get(target) in CRACKED_PICKUPS:
                unchanged |= not (
                    previous.cells.get(target) == CRACKED_PICKUPS[b.cells[target]]
                    and target in previous.hard
                    and stock(a) == stock(b) and confirmed_cost(previous, b)
                )
            elif target is not None and b.cells.get(target) not in (".", "D", "S", "?", "_"):
                unchanged |= not (
                    stock(a) == stock(b)
                    and (
                        (
                            (a.toolbar_picks == b.toolbar_picks or confirmed_cost(previous, b))
                            and cleared_after_scroll(previous, b, target)
                        )
                        or (
                            not previous.treasure
                            and b.treasure is not None
                            and b.cells.get(target) in ("R", "T")
                            and confirmed_cost(previous, b)
                        )
                    )
                )
            if previous and previous.silver != b.silver:
                unchanged = False
            # 奖励动画遮住顶部库存数字时画面可能看似稳定但格子已被遮挡，等数字恢复再确认。
            missing = (
                [
                    key
                    for key in ("picks", "gold", "drills", "bombs")
                    if getattr(b, key) is None
                    and (previous is None or getattr(previous, key) is not None)
                ]
                if stage in ("after", "selected")
                else []
            )
            if missing and not noted:
                noted = True
                history.record("overlay", missing=missing)
            # 压缩导致库存持续读不清时，只对本步改用原生双帧，不沿用旧库存。
            if (
                missing and stream and not native and index < limit - 2
                and monotonic() - started >= NATIVE_RECHECK_AFTER
            ):
                history.record("inventory_recheck", missing=missing)
                native = True
                first = a = None
                continue
            changed_tiles = meta["changed_tiles"]
            matched = (
                not missing
                and not unchanged
                and (not native or stock(a) == stock(b))
                and (expected is None or b.selected == expected)
                and a.selected == b.selected
                and same_view(a, b)
            )
            paid = (
                matched and stage == "after" and stock(a) == stock(b)
                and confirmed_cost(previous, b)
            )
            consistent = consistent + 1 if paid and changed_tiles <= 4 else 0
            if matched and (
                stage != "after"
                or changed_tiles == 0
                or (changed_tiles == 1 and paid)
                # 矿工和掉落物会持续移动。普通镐连续三帧识别一致且确认扣镐才提前放行。
                or (
                    consistent >= 2
                    and previous.selected == "pick"
                    and not previous.treasure
                    and not b.treasure
                    and not b.alarm
                    and previous.multiplier == b.multiplier == 1
                    and "?" not in b.cells.values()
                )
                # 奖励露出的宝石堆会持续闪光，不能等格子完全静止再确认。
                or (b.treasure is not None and not b.treasure[3])
            ):
                # 遮挡或切换道具后两帧读数可能不同。视频最多多取一帧，仍有分歧则保留未知值。
                if (
                    stage in ("after", "selected") and stream and not native
                    and not video_inventory_retry
                    and stock(a) != stock(b) and index < limit - 1 and monotonic() < deadline
                ):
                    video_inventory_retry = True
                    first, a = img, b
                    continue
                meta.update(checks=index + 1, stable_ms=round((monotonic() - started) * 1000))
                verify_inventory(a, b)
                b.alarm = a.alarm or b.alarm
                history.frame(stage, img, b, meta)
                return img, b, meta
            if index == limit - 1:
                break
            if monotonic() >= deadline:
                # 原生截图较慢，前两帧库存冲突时最多补一帧，仍要求连续两帧一致。
                if not native or extra_inventory_frame or stock(a) == stock(b):
                    break
                extra_inventory_frame = True
            first, a = img, b
        if a is None or b is None:
            raise ValueError("未取得连续矿区画面，未重复点击")
        if not unchanged:
            history.frame("unstable", first, a, dict(last_meta))
        history.frame(stage, img, b, dict(last_meta))
        report(img, b, None, None, completed)
        if unchanged and blast is not None:
            raise ValueError("未确认爆炸区域清空，已暂停，未重复使用炸药")
        if unchanged:
            raise ValueError("未确认棋盘变化，停止重复点击")
        if missing:
            names = {"picks": "普通镐", "gold": "金镐", "drills": "钻头", "bombs": "炸药"}
            raise ValueError("未确认库存：" + "、".join(names[k] for k in missing))
        raise ValueError("道具或棋盘未稳定")

    def leave_cave(board):
        # 依次核对「返回」按钮、退出确认框，并等系统超大钻头动画结束后再识别普通矿区。
        point = cave_return_point(read_frame())
        if not point:
            raise ValueError("未找到藏宝洞返回按钮，未退出")
        tap("return", *point)
        deadline = monotonic() + 4
        confirm = None
        while monotonic() < deadline:
            wait(0.15)
            confirm = exit_prompt(read_frame())
            if confirm:
                break
        if not confirm:
            raise ValueError("未确认退出藏宝洞弹窗，未点击确认")
        wait(0.12)
        if exit_prompt(read_frame()) != confirm:
            raise ValueError("退出藏宝洞弹窗已变化，未点击确认")
        before = stock(board)
        tap("confirm", *confirm)
        # 过渡帧可能被误识别成普通棋盘，按实测动画时长等待后再取连续稳定画面。
        started = monotonic()
        deadline = started + 16
        seen = None
        while monotonic() < deadline:
            wait(0.2)
            try:
                frame = read_frame()
                nb = scan_frame(frame)
            except (CaveHint, ValueError):
                seen = None
                continue
            if nb.multiplier != 1 or monotonic() - started < RETURN_SETTLE:
                seen = None
                continue
            if seen is None:
                seen = (frame, nb)
                continue
            if same_view(seen[1], nb):
                verify_inventory(seen[1], nb)
                history.record(
                    "returned",
                    before=before,
                    after=stock(nb),
                    multiplier=board.multiplier,
                )
                return frame, nb
            seen = (frame, nb)
        raise ValueError("未确认返回普通矿山，请检查手机画面")

    def connect_video(ref):
        nonlocal stream
        retry = {}
        candidate = Live(adb)
        resources.callback(candidate.close)
        # 首帧偶有压缩或动画干扰，短暂重采；每次都必须匹配原生截图。
        for attempt in range(3):
            video = candidate.next(stop)
            if video is None or video.shape != shape:
                break
            try:
                check = scan_frame(video)
            except CaveHint:
                raise
            except ValueError:
                break
            if check.selected == ref.selected and same_view(
                check, ref, ignore_progress=True
            ):
                verify_inventory(ref, check)
                check.alarm = ref.alarm or check.alarm
                stream = candidate
                return video, check, {}
            diff = [pos for pos, v in ref.cells.items() if check.cells.get(pos) != v]
            history.record("video_mismatch", attempt=attempt + 1, cells=diff)
        else:
            # 仅在连续三帧都能解码、但棋盘不一致时安排一次重连。
            retry = {pos: ref.cells[pos] for pos in diff}
        candidate.close()
        history.record("fallback", reason="视频与原生截图不一致")
        return None, None, retry

    retry_cells = {}
    if steps > 0:
        # 以原生截图校验坐标系，避免设备自动降低视频分辨率后点击偏移。
        original, ref, _ = capture()
        shape = original.shape
        video, check, retry_cells = connect_video(ref)
    if stream:
        # 原生截图与匹配的视频帧已做双帧校验。
        img, b = video, check
        history.frame("initial", img, b, dict(last_meta))
    else:
        img, b, _ = stable("initial")
    while True:
        history.step = completed + 1
        leave, why = cave_exit(b, special)
        if leave:
            history.record(
                "cave_exit", reason=why, depth=b.cave_depth, multiplier=b.multiplier
            )
            if steps <= 0:
                raise ValueError(why + "，只读预览不点击")
            img, b = leave_cave(b)
            if completed < steps:
                history.frame("resumed", img, b, dict(last_meta))
        if steps > 0 and completed >= steps:
            report(img, b, None, None, completed)
            return completed
        replans = 0
        while True:
            try:
                score, tool, pos, reason = decision(b, special)
            except ValueError:
                report(img, b, None, None, completed)
                raise
            history.record(
                "plan",
                score=score,
                special=special,
                tool_costs=tool_costs(b),
                silver=b.silver,
                tool=tool,
                pos=pos,
                xy=b.point(pos),
                reason=reason,
                mode=last_meta["mode"],
            )
            report(img, b, tool, pos, completed)
            if steps <= 0:
                return completed
            if b.selected == tool:
                break
            tap("tool", *b.tools[tool])
            wait(0.06)
            img, check, meta = stable("selected", expected=tool, interval=0.05)
            if check.selected != tool:
                raise ValueError("切换道具后状态不符")
            if not same_view(check, b):
                # 横幅或奖励动画可能遮挡格子；换道具不应改变棋盘，按新稳定画面重新评估。
                replans += 1
                changed = [
                    list(p)
                    for p in b.cells
                    if check.cells.get(p) != b.cells[p]
                ]
                history.record("replan", cells=changed, mode=meta["mode"])
                if replans > 3:
                    raise ValueError("切换道具后画面反复变化，已暂停")
                b = check
                continue
            if tool == "bomb" and check.bombs != b.bombs:
                raise ValueError("切换道具时炸药数量变化，未放置炸药")
            if tool == "drill" and check.drills != b.drills:
                raise ValueError("切换道具时钻头数量变化，未放置钻头")
            b = check
            break
        if tool in SPECIAL and decision(b, special)[1:3] != (tool, pos):
            raise ValueError("切换后预期收益变化，未放置道具")
        tap("mine", *b.point(pos))
        if b.multiplier < HIGH_MINE_MIN and b.treasure and not b.treasure[3]:
            dismiss_reward(b)
        rolling = b.treasure is not None or pos[0] == 0 or tool != "pick"
        wait(0.55 if tool != "pick" else 0.20 if rolling else 0.10)
        img, after, _ = stable(
            "after",
            previous=b,
            interval=0.045 if rolling else 0.02,
            blast=pos if tool == "bomb" else None,
            target=None if rolling or b.cells[pos] == "P" else pos,
            area=set(coverage(b.cells, tool, pos)),
        )
        if b.treasure and after.treasure and b.treasure[:3] == after.treasure[:3]:
            after.treasure_drop = b.treasure[3] - after.treasure[3]
        completed += 1
        history.record(
            "confirmed",
            tool=tool,
            target=b.cells[pos],
            silver=b.silver,
            mode=last_meta["mode"],
        )
        b = after
        # 以点击后已确认的原生画面为基准，差异格变化后再校验，失败则继续原生截图。
        if completed < steps and retry_cells and any(
            b.cells.get(pos) != value for pos, value in retry_cells.items()
        ):
            retry_cells = {}
            video, check, _ = connect_video(b)
            if stream:
                img, b = video, check
                history.record("video_restored", after_step=completed)
        # 最后一镐也复查五倍及以上矿山是否需要退出，不超出步数继续采矿。
        if completed >= steps and b.multiplier < HIGH_MINE_MIN:
            report(img, b, None, None, completed)
            return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=0, help="实际操作次数，默认只预览")
    parser.add_argument("--serial")
    args = parser.parse_args()

    def report(img, b, tool, pos, completed):
        if tool:
            for r in sorted({p[0] for p in b.cells}):
                print(" ".join(b.cells[r, c] for c in range(6)))
            print(completed + 1, tool, pos, b.point(pos), flush=True)

    run(args.serial, args.steps, Event(), report)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"已暂停，{exc}")
