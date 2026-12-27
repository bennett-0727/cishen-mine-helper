import unittest
from threading import Event
from unittest.mock import patch

from mine import ROOT, classify, cv, decision, run, same_view, scan


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.frame = cv.imread(str(ROOT / "samples/now.png"))

    def test_alarm(self):
        cv.circle(self.frame, (540, 444), 12, (10, 20, 245), -1)
        board = scan(self.frame)
        self.assertTrue(board.alarm)
        self.assertTrue(
            same_view(board, scan(cv.imread(str(ROOT / "samples/now.png"))))
        )

    def test_real_alarm(self):
        b = scan(cv.imread(str(ROOT / "samples/alert.png")))
        self.assertTrue(b.alarm)
        self.assertEqual(b.cells[0, 4], "p")
        self.assertEqual(decision(b)[1], "pick")

    def test_separate_reward_colors_are_not_cave(self):
        # 飞溅紫晶和蓝宝石在不同位置，不能合并成同一洞口。
        cv.rectangle(self.frame, (80, 720), (110, 750), (251, 125, 180), -1)
        cv.rectangle(self.frame, (310, 720), (335, 745), (248, 230, 120), -1)
        self.assertFalse(scan(self.frame).silver)

    def test_cave_hint(self):
        cv.rectangle(self.frame, (80, 720), (129, 760), (251, 125, 180), -1)
        cv.rectangle(self.frame, (95, 730), (119, 755), (248, 230, 120), -1)
        with self.assertRaisesRegex(ValueError, "藏宝洞"):
            scan(self.frame)

    def test_cancel_before_tap(self):
        stop = Event()
        with (
            patch(
                "mine.subprocess.check_output",
                return_value=cv.imencode(".png", self.frame)[1].tobytes(),
            ),
            patch("mine.subprocess.run") as tap,
            patch("mine.History"),
            patch("mine.Live"),
        ):
            with self.assertRaises(InterruptedError):
                run("demo", 3, stop, lambda *args: stop.set())
            tap.assert_not_called()

    def test_red_glow(self):
        a = cv.imread(str(ROOT / "samples/alarm_pulse.png"))
        for x in (0, 80):
            self.assertEqual(classify(a[:, x : x + 80], near_lamp=True), "c")

    def test_larger_treasure(self):
        import numpy as np

        from mine import find_treasure

        for name, remaining in (("rock5", 50), ("treasure", 0)):
            img = cv.imread(str(ROOT / f"samples/{name}.png"))
            b = scan(img)
            scale = 80 / b.pitch
            x, y = round(b.center * scale) + 80, round(b.line * scale) - 80
            tile = cv.resize(
                img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )[y : y + 160, x : x + 160]
            region = np.zeros((560, 480, 3), np.uint8)
            region[320:, 80:320] = cv.resize(tile, (240, 240))
            self.assertEqual(find_treasure(region, 6), (-2, 1, 3, remaining))
