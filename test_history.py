import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import mine
from mine import ROOT, cv, run, scan


class PlainTracker:
    # 直接 mock scan 的用例需要逐次消费模拟识别结果，绕开帧差缓存。
    def __init__(self):
        self.mode = "full"
        self.last_ms = 0.0
        self.changed_tiles = 0

    def scan(self, img):
        return mine.scan(img)

    def summary(self):
        return {"modes": {"full": 0, "diff": 0, "cached": 0}, "avg_ms": {}, "fallbacks": {}}


class NoisyTracker(PlainTracker):
    # 模拟宝石露出后格子持续闪动，changed_tiles 一直不为 0。
    def scan(self, img):
        self.changed_tiles = 5
        return mine.scan(img)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.enterContext(patch("history.LOGS", self.folder))
        self.live = self.enterContext(patch("mine.Live")).return_value
        self.live.next.return_value = None
        self.tap = self.enterContext(patch("mine.subprocess.run"))
        self.frames = self.enterContext(patch("mine.subprocess.check_output"))
        self.frames.return_value = (ROOT / "samples/now.png").read_bytes()

    def events(self):
        return [
            json.loads(s)
            for s in next(self.folder.glob("*.jsonl")).read_text().splitlines()
        ]

    def simulate(self, steps):
        with patch.object(Event, "wait", return_value=False):
            run("private-id", steps, Event(), lambda *args: None)

    def simulate_pick(self, steps, pos=(0, 4)):
        # 机制类用例固定为普通镐落点，避免策略调整改变所需帧序列。
        with patch("mine.decision", return_value=(10, "pick", pos, "测试矿点")):
            self.simulate(steps)

    def test_unknown_screen(self):
        self.frames.return_value = (ROOT / "samples/info.png").read_bytes()
        with self.assertRaises(ValueError):
            self.simulate(1)
        self.assertEqual(self.events()[-1]["event"], "error")
        self.assertFalse(list(self.folder.glob("*.png")))
        self.tap.assert_not_called()

    def test_no_change(self):
        with self.assertRaisesRegex(ValueError, "未确认"):
            self.simulate_pick(1)
        events = self.events()
        self.assertEqual(
            [e["event"] for e in events],
            ["start", "fallback", "initial", "plan", "tap", "after", "tracker", "error"],
        )
        self.assertTrue(events[3]["reason"])
        self.assertEqual(events[3]["xy"], events[4]["xy"])
        self.assertNotIn("private-id", str(events))
        for i in (2, 5):
            self.assertTrue((self.folder / events[i]["image"]).exists())

    def test_preview(self):
        self.simulate(0)
        self.assertEqual(self.events()[-1]["event"], "finish")
        self.tap.assert_not_called()

    def test_two_actions(self):
        self.frames.side_effect = [self.frames.return_value] + [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("now", "fresh", "now")
            for _ in range(2)
        ]
        self.simulate_pick(2)
        events = self.events()
        self.assertEqual([e["step"] for e in events if e["event"] == "after"], [1, 2])
        self.assertEqual(events[-1]["confirmed"], 2)
        self.assertEqual(self.tap.call_count, 2)

    def test_rotation(self):
        for i in range(100):
            (self.folder / f"mine-20250101-091011-{i:06d}.jsonl").touch()
        self.simulate(0)
        self.assertEqual(len(list(self.folder.glob("*.jsonl"))), 100)
        self.assertFalse((self.folder / "mine-20250101-091011-000000.jsonl").exists())

    def test_skip_stale_and_rolling_frames(self):
        self.frames.side_effect = [self.frames.return_value] + [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("now", "now", "now", "now", "fresh", "stone7", "stone7")
        ]
        self.simulate_pick(1)
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.assertEqual(self.tap.call_count, 1)

    def test_stream_disconnect(self):
        self.live.next.side_effect = [cv.imread(str(ROOT / "samples/now.png")), None]
        old = self.frames.return_value
        new = (ROOT / "samples/fresh.png").read_bytes()
        self.frames.side_effect = [old, new, new]
        self.simulate_pick(1)
        self.assertTrue(any(row["event"] == "fallback" for row in self.events()))
        self.tap.assert_called_once()
        self.assertTrue(self.live.close.called)

    def test_replay_statistics(self):
        from review import summary

        self.frames.side_effect = [self.frames.return_value] + [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("now", "fresh")
            for _ in range(2)
        ]
        self.simulate_pick(1)
        events = self.events()
        self.assertIn("镐头 1", summary(events))
        self.assertIn("已确认 0 步", summary(events[:4]))
        self.assertIn("已确认 1 步", summary(events[:-1]))

    def test_log_recognition_meta(self):
        self.frames.side_effect = [self.frames.return_value] + [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("now", "fresh")
            for _ in range(2)
        ]
        self.simulate_pick(1)
        events = self.events()
        for e in events:
            if e["event"] in ("initial", "after"):
                self.assertIn(e["mode"], ("full", "diff", "cached"))
                self.assertIsInstance(e["scan_ms"], float)
                self.assertIsInstance(e["hard"], list)
        plan = next(e for e in events if e["event"] == "plan")
        self.assertIn(plan["mode"], ("full", "diff", "cached"))
        tracker = next(e for e in events if e["event"] == "tracker")
        self.assertEqual(set(tracker["modes"]), {"full", "diff", "cached"})
        self.assertGreaterEqual(sum(tracker["modes"].values()), 2)
        self.assertEqual(tracker["fallbacks"], {})
        self.assertEqual(
            set(tracker["avg_ms"]), {k for k, v in tracker["modes"].items() if v}
        )
        self.assertEqual(events[-1]["event"], "finish")

    def test_overlay_waits_clean_inventory(self):
        from dataclasses import replace

        rows = {
            (r, c): ("y" if r == 0 else ".")
            for r in (-2, -1, 0)
            for c in range(6)
        }
        rows[-2, 1], rows[-1, 1], rows[0, 4] = "P", "Y", "P"
        base = replace(
            scan(cv.imread(str(ROOT / "samples/now.png"))),
            cells=rows,
            hard=set(),
        )
        occluded = replace(base, cells={**rows, (0, 4): "."}, picks=None)
        clean = replace(occluded, picks=9)
        with (
            patch("mine.Tracker", PlainTracker),
            patch(
                "mine.scan",
                side_effect=[base, base, base, occluded, occluded, clean],
            ) as scanned,
        ):
            self.simulate_pick(1)
        events = self.events()
        self.assertEqual(scanned.call_count, 6)
        overlay = next(e for e in events if e["event"] == "overlay")
        self.assertEqual(overlay["missing"], ["picks"])
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(self.tap.call_count, 1)

    def test_tool_switch_replans_after_overlay(self):
        from dataclasses import replace

        rows = {
            (r, c): ("y" if r == 0 else ".")
            for r in (-2, -1, 0)
            for c in range(6)
        }
        rows[-2, 1], rows[-1, 1] = "P", "Y"
        base = replace(
            scan(cv.imread(str(ROOT / "samples/now.png"))),
            cells=rows,
            hard=set(),
            selected="pick",
        )
        banner = replace(base, selected="drill", cells={**rows, (-2, 1): "y"})
        after = replace(banner, cells={**rows, (-2, 1): ".", (0, 3): "."})
        with (
            patch("mine.Tracker", PlainTracker),
            patch(
                "mine.scan",
                side_effect=[base, base, base, banner, banner, after, after],
            ),
            patch("mine.decision", return_value=(10, "drill", (-2, 3), "测试钻头")),
        ):
            self.simulate(1)
        events = self.events()
        self.assertEqual(
            [e["kind"] for e in events if e["event"] == "tap"], ["tool", "mine"]
        )
        replan = next(e for e in events if e["event"] == "replan")
        self.assertEqual(replan["cells"], [[-2, 1]])
        self.assertEqual(sum(e["event"] == "plan" for e in events), 2)
        self.assertEqual(events[-1]["confirmed"], 1)

    def test_after_requires_effect_in_area(self):
        from dataclasses import replace

        rows = {
            (r, c): ("y" if r == 0 else ".")
            for r in (-5, -4, -3, -2, -1, 0)
            for c in range(6)
        }
        rows[-5, 5], rows[-2, 1] = "C", "P"
        base = replace(
            scan(cv.imread(str(ROOT / "samples/now.png"))),
            cells=rows,
            hard=set(),
        )
        flick = replace(base, cells={**rows, (-5, 5): "c"})
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base, base] + [flick] * 40),
            self.assertRaisesRegex(ValueError, "未确认棋盘变化"),
        ):
            self.simulate_pick(1, pos=(0, 4))
        self.assertEqual(self.tap.call_count, 1)

    def test_wait_for_explosion(self):
        # 真实回放：连续两帧都可能停在矿工举炸药的阶段。
        self.frames.side_effect = [
            (ROOT / f"samples/blast{i}.png").read_bytes()
            for i in (8, 8, 8, 9, 9, 10, 10)
        ]
        # 继续回放旧版本已放置的炸药，独立验证动画结束判定。
        with patch("mine.decision", return_value=(198, "bomb", (-4, 3), "历史回放")):
            self.simulate(1)
        after = next(e for e in self.events() if e["event"] == "after")
        self.assertEqual(after["cells"][1][4], ".")
        self.assertEqual(after["cells"][2][5], ".")
        self.tap.assert_called_once()

    def test_blast_with_scroll(self):
        self.frames.side_effect = [
            (ROOT / f"samples/blast{i}.png").read_bytes() for i in (7, 7, 7, 8, 8)
        ]
        # 继续回放旧版本已放置的炸药，独立验证动画结束判定。
        with patch("mine.decision", return_value=(198, "bomb", (-1, 1), "历史回放")):
            self.simulate(1)
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.tap.assert_called_once()

    def test_stock_changes_when_selecting_bomb(self):
        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        board.cells = {
            (-2, 2): ".",
            (-2, 1): "P",
            (-2, 3): "P",
            (-2, 0): "p",
            (-4, 2): "p",
            (-3, 2): "Y",
        }
        board.hard = {p for p, v in board.cells.items() if v in "Pp"}
        board.bombs = 120
        from dataclasses import replace

        selected = replace(board, selected="bomb", bombs=119)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[board, board, board, selected, selected]),
            patch("mine.History"),
            self.assertRaisesRegex(ValueError, "未放置炸药"),
        ):
            self.simulate(1)
        self.tap.assert_called_once()
        self.assertEqual(
            self.tap.call_args.args[0][-2:], list(map(str, board.tools["bomb"]))
        )

    def cave_frame(self):
        img = cv.imread(str(ROOT / "samples/now.png"))
        cv.rectangle(img, (80, 720), (129, 760), (251, 125, 180), -1)
        cv.rectangle(img, (95, 730), (119, 755), (248, 230, 120), -1)
        return cv.imencode(".png", img)[1].tobytes()

    def test_transient_cave_after_tap(self):
        old = self.frames.return_value
        new = (ROOT / "samples/fresh.png").read_bytes()
        self.frames.side_effect = [old, old, old, new, self.cave_frame(), new, new]
        self.simulate_pick(1)
        self.tap.assert_called_once()
        self.assertEqual(self.frames.call_count, 7)
        hint = next(e for e in self.events() if e["event"] == "cave_hint")
        self.assertTrue((self.folder / hint["crop"]).exists())
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_persistent_cave_after_tap(self):
        self.frames.side_effect = [self.frames.return_value] * 3 + [
            self.cave_frame()
        ] * 40
        with self.assertRaisesRegex(ValueError, "藏宝洞"):
            self.simulate(2)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["event"], "error")

    def test_retry_transient_cave_multiplier_ocr(self):
        from dataclasses import replace

        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        after = replace(base, cells={**base.cells, (0, 4): "."})
        with (
            patch("mine.Tracker", PlainTracker),
            patch(
                "mine.scan",
                side_effect=[
                    base,
                    base,
                    base,
                    ValueError("无法确认藏宝洞倍率"),
                    after,
                    after,
                ],
            ),
        ):
            self.simulate_pick(1, pos=(0, 4))
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(events[-1]["event"], "finish")

    def test_prolonged_mining_animation_not_cave_hint(self):
        old = self.frames.return_value
        new = (ROOT / "samples/fresh.png").read_bytes()
        cave = self.cave_frame()
        self.frames.side_effect = [
            old,
            old,
            old,
            new,
            cave,
            cave,
            cave,
            new,
            new,
        ]
        self.simulate_pick(1)
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(sum(e["event"] == "cave_hint" for e in events), 1)
        self.tap.assert_called_once()

    def test_alarm_does_not_interrupt(self):
        self.frames.side_effect = [
            (ROOT / f"samples/{name}.png").read_bytes()
            for name in ("before_alert",) * 3 + ("alert",) * 2
        ]
        self.simulate(1)
        self.assertTrue(
            next(e for e in self.events() if e["event"] == "after")["alarm"]
        )
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.tap.assert_called_once()

    def test_treasure_progress(self):
        self.frames.side_effect = [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in (
                "rock4",
                "rock4",
                "rock4",
                "rock5",
                "rock5",
                "treasure",
                "treasure",
                "treasure3",
                "treasure3",
                "after_jade",
                "after_jade",
            )
        ]
        self.simulate(3)
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 3)
        self.assertEqual(
            [e["kind"] for e in events if e["event"] == "tap"],
            ["mine", "mine", "mine", "dismiss"],
        )
        self.assertEqual(
            [e["treasure"][-1] for e in events if e.get("treasure")], [75, 50, 0]
        )

    def test_unchanged_rock(self):
        self.frames.return_value = (ROOT / "samples/rock5.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "未确认"):
            self.simulate(1)
        self.tap.assert_called_once()

    def test_retry_single_video_mismatch(self):
        self.live.next.side_effect = [
            cv.imread(str(ROOT / f"samples/{name}.png"))
            for name in ("fresh", "now", "fresh", "fresh")
        ]
        self.frames.side_effect = [self.frames.return_value] * 3 + [
            (ROOT / "samples/fresh.png").read_bytes()
        ] * 2
        self.simulate_pick(1)
        self.assertFalse(any(e["event"] == "fallback" for e in self.events()))
        self.assertEqual(self.frames.call_count, 1)
        self.tap.assert_called_once()

    def test_silver_after_pick(self):
        self.frames.side_effect = [
            (ROOT / f"samples/{name}.png").read_bytes()
            for name in (
                "now",
                "now",
                "now",
                "goHere",
                "goHere",
                "silver",
                "silver2",
                "silver2",
            )
        ]
        self.simulate_pick(1)
        events = self.events()
        self.assertEqual(
            [e["kind"] for e in events if e["event"] == "tap"], ["mine", "silver"]
        )
        self.assertTrue(next(e for e in events if e["event"] == "after")["silver"])
        self.assertEqual(events[-1]["confirmed"], 1)

    def test_silver_read_only(self):
        self.frames.return_value = (ROOT / "samples/goHere.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "白银矿山"):
            self.simulate(0)
        self.tap.assert_not_called()

    def test_silver_return_pauses(self):
        frames = [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("silver2", "silver2", "silver2", "silver", "silver")
        ]
        self.frames.side_effect = frames
        with self.assertRaisesRegex(ValueError, "退出藏宝洞"):
            self.simulate(1)
        events = self.events()
        self.assertEqual(self.tap.call_count, 1)
        self.assertTrue(next(e for e in events if e["event"] == "plan")["silver"])
        returned = next(e for e in events if e["event"] == "returned")
        self.assertEqual(returned["before"]["gold"], 4290)
        self.assertEqual(returned["after"]["picks"], 6)
        self.assertEqual(events[-1]["event"], "error")

    def test_silver_plan_and_summary(self):
        from review import summary

        board = scan(cv.imread(str(ROOT / "samples/silver2.png")))
        after = scan(cv.imread(str(ROOT / "samples/silver2.png")))
        after.cells[(-1, 0)] = "."
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[board, board, board, after, after]),
        ):
            self.simulate(1)
        events = self.events()
        self.assertTrue(next(e for e in events if e["event"] == "plan")["silver"])
        self.assertTrue(
            next(e for e in events if e["event"] == "confirmed")["silver"]
        )
        self.assertIn("藏宝洞  镐头 1", summary(events))

    def test_treasure_stage_change(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        base_cells = {
            (r, c): "." for r in range(-6, 1) for c in range(6)
        }
        for pos in [(-1, 0), (-1, 1), (0, 0), (0, 1)]:
            base_cells[pos] = "R"
        after_cells = {
            (r, c): "." for r in range(-6, 1) for c in range(6)
        }
        for r in (-2, -1, 0):
            for c in (0, 1, 2):
                after_cells[r, c] = "R"
        base = replace(
            board,
            cells=base_cells,
            hard=set(),
            alarm=True,
            treasure=(-1, 0, 2, 25),
        )
        after = replace(
            base,
            cells=after_cells,
            treasure=(-2, 0, 3, 60),
        )
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base, base, after, after]),
        ):
            self.simulate_pick(1, pos=(0, 0))
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(
            next(e for e in events if e["event"] == "after")["treasure"],
            [-2, 0, 3, 60],
        )

    def test_treasure_progress_noise_not_confirmed(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        rows = {(r, c): "." for r in range(-6, 1) for c in range(6)}
        for pos in [(-1, 0), (-1, 1), (0, 0), (0, 1)]:
            rows[pos] = "R"
        base = replace(
            board,
            cells=rows,
            hard=set(),
            alarm=True,
            treasure=(-1, 0, 2, 50),
        )
        flick = replace(base, treasure=(-1, 0, 2, 49))
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base, base] + [flick] * 40),
            self.assertRaisesRegex(ValueError, "未确认棋盘变化"),
        ):
            self.simulate_pick(1, pos=(0, 0))

    def test_treasure_small_progress_drop(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        rows = {(r, c): "." for r in range(-6, 1) for c in range(6)}
        for pos in [(-1, 0), (-1, 1), (0, 0), (0, 1)]:
            rows[pos] = "R"
        base = replace(
            board,
            cells=rows,
            hard=set(),
            alarm=True,
            treasure=(-1, 0, 2, 50),
        )
        # 模拟不升级阶段的小幅进度下降（约 3%）。
        after = replace(base, treasure=(-1, 0, 2, 47))
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base, base, after, after]),
        ):
            self.simulate_pick(1, pos=(0, 0))
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(
            next(e for e in events if e["event"] == "after")["treasure"],
            [-1, 0, 2, 47],
        )

    def test_treasure_reveal_with_animation(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        rows = {(r, c): "." for r in range(-6, 1) for c in range(6)}
        for r in (-2, -1, 0):
            for c in (0, 1, 2):
                rows[r, c] = "R"
        base = replace(
            board,
            cells=rows,
            hard=set(),
            alarm=True,
            treasure=(-2, 0, 3, 23),
        )
        cells = dict(rows)
        for r in (-2, -1, 0):
            for c in (0, 1, 2):
                cells[r, c] = "T"
        revealed = replace(base, cells=cells, treasure=(-2, 0, 3, 0))
        with (
            patch("mine.Tracker", NoisyTracker),
            patch("mine.scan", side_effect=[base, base, base, revealed, revealed]),
        ):
            self.simulate_pick(1, pos=(-1, 1))
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertEqual(
            next(e for e in events if e["event"] == "after")["treasure"],
            [-2, 0, 3, 0],
        )

    def test_scroll_with_same_label_in_target_cell(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        before_rows = {
            (r, c): ("W" if (r, c) == (0, 5) else ".")
            for r in range(-6, 1)
            for c in range(6)
        }
        before = replace(board, cells=before_rows, hard=set())
        after_rows = {
            (r, c): "." for r in range(-6, 1) for c in range(6)
        }
        for r in range(-5, 1):
            for c in range(6):
                after_rows[r - 1, c] = before.cells[r, c]
        after_rows[(-6, 0)] = "C"
        after_rows[(-6, 2)] = "Y"
        after_rows[(0, 5)] = "W"
        after = replace(before, cells=after_rows)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before, before, before, after, after]),
        ):
            self.simulate_pick(1, pos=(0, 5))
        events = self.events()
        self.assertEqual(events[-1]["confirmed"], 1)
        self.assertNotIn("未确认棋盘变化", str(events))

    def test_cave_return_flow(self):
        frames = [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in (
                "silver2",
                "silver2",
                "silver2",
                "silver2",
                "exit_dialog",
                "exit_dialog",
                "silver",
                "fresh",
                "fresh",
                "now",
                "now",
            )
        ]
        self.frames.side_effect = frames
        with (
            patch.object(Event, "wait", return_value=False),
            patch(
                "mine.cave_exit",
                side_effect=[(True, "洞内收益不足，返回普通矿山"), (False, "")],
            ),
            patch("mine.RETURN_SETTLE", 0),
        ):
            run("private-id", 1, Event(), lambda *args: None)
        events = self.events()
        self.assertEqual(
            [e["kind"] for e in events if e["event"] == "tap"],
            ["return", "confirm", "mine"],
        )
        self.assertTrue(any(e["event"] == "cave_exit" for e in events))
        returned = next(e for e in events if e["event"] == "returned")
        self.assertEqual(returned["before"]["gold"], 4290)
        self.assertEqual(returned["after"]["gold"], 4353)
        self.assertEqual(returned["multiplier"], 2)
        self.assertEqual(events[-1]["confirmed"], 1)
