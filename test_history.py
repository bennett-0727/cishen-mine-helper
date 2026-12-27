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

    def test_paid_pick_uncovers_treasure_above_line(self):
        from dataclasses import replace

        b = scan(cv.imread(str(ROOT / "samples/now.png")))
        before = replace(b, cells={**b.cells, (-3, 1): "Y"}, alarm=True)
        after = replace(before, cells={**before.cells, (-3, 1): "R"},
                        treasure=(-3, 0, 2, 76), picks=before.picks - 1)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before] * 3 + [after] * 40),
        ):
            self.simulate_pick(1, (-3, 1))
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_live_preview_separate_from_confirmed_steps(self):
        self.frames.side_effect = [self.frames.return_value] * 3 + [
            (ROOT / "samples/fresh.png").read_bytes()
        ] * 2
        previews, reports = [], []
        with patch.object(Event, "wait", return_value=False), patch(
            "mine.decision", return_value=(10, "pick", (0, 4), "测试矿点")
        ):
            run("private-id", 1, Event(), lambda *a: reports.append(a[-1]),
                preview=lambda img, b: previews.append(b.cells.copy()))
        self.assertEqual(reports, [0, 1])
        self.assertEqual(len(previews), 5)
        self.assertNotEqual(previews[0], previews[-1])
        self.tap.assert_called_once()

    def test_drill_pickup_waits_for_matching_crack_and_cost(self):
        from dataclasses import replace

        pos = (-3, 5)
        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        cells = {p: "." for p in base.cells}
        cells[-2, 2] = "W"
        before = replace(base, cells={**cells, pos: "J"}, hard={pos}, picks=0, gold=1102)
        cracked = replace(before, cells={**cells, pos: "G"}, hard=set(), gold=1101)
        wrong = replace(cracked, cells={**cells, pos: "F"})
        unpaid = replace(cracked, gold=1102)
        cleared = replace(cracked, cells=cells, gold=1100, drills=base.drills + 1)
        frames = [before] * 3 + [wrong] * 2 + [unpaid] * 2 + [cracked] * 2 + [cleared] * 2
        with patch("mine.Tracker", PlainTracker), patch("mine.scan", side_effect=frames):
            self.simulate(2)
        events = self.events()
        self.assertEqual([e["target"] for e in events if e["event"] == "confirmed"], ["J", "G"])
        self.assertEqual([e["checks"] for e in events if e["event"] == "after"], [6, 2])
        self.assertEqual(self.tap.call_count, 2)

    def test_cement_chest_cracks_then_clears(self):
        from dataclasses import replace

        pos = (-2, 4)
        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        cells = {p: "." for p in base.cells}
        before = replace(base, cells={**cells, pos: "X"}, hard={pos}, picks=0)
        cracked = replace(before, cells={**cells, pos: "Z"}, hard=set(), gold=base.gold - 1)
        cleared = replace(cracked, cells=cells, gold=base.gold - 2)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before] * 3 + [cracked] * 2 + [cleared] * 2),
        ):
            self.simulate(2)
        events = self.events()
        self.assertEqual(
            [e["target"] for e in events if e["event"] == "confirmed"], ["X", "Z"]
        )
        self.assertEqual(self.tap.call_count, 2)

    def test_hard_bomb_pickup_takes_two_confirmed_hits(self):
        from dataclasses import replace

        pos = (-2, 0)
        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        cells = {p: "." for p in base.cells}
        cells[-1, 0] = "W"
        before = replace(base, cells={**cells, pos: "A"}, hard={pos}, picks=1)
        cracked = replace(before, cells={**cells, pos: "F"}, hard=set(), picks=0)
        cleared = replace(cracked, cells=cells, gold=base.gold - 1, bombs=base.bombs + 1)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before] * 3 + [cracked] * 2 + [cleared] * 40),
        ):
            self.simulate(2)
        events = self.events()
        self.assertEqual([e["target"] for e in events if e["event"] == "confirmed"], ["A", "F"])
        self.assertEqual(self.tap.call_count, 2)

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

    def test_review_uses_new_board_after_return_and_replan(self):
        from review import replay_entries

        cave = dict(event="after", step=66, silver=True)
        returned = dict(event="returned", step=67)
        plan = dict(event="plan", step=67, tool="drill")
        selected = dict(event="selected", step=67, silver=False)
        final = dict(event="plan", step=67, tool="pick")
        after = dict(event="after", step=67)
        events = [cave, returned, plan, selected, after]
        self.assertEqual(replay_entries(events), [(selected, plan, after)])
        self.assertEqual(replay_entries(events[:3]), [(None, plan, None)])
        events.insert(-1, final)
        self.assertEqual(replay_entries(events), [(selected, final, after)])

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

    def test_one_animated_tile_requires_confirmed_cost(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))
        base = replace(board, selected="drill", drills=251)
        changed = replace(base, cells={**base.cells, (0, 4): "."})
        spent = replace(changed, drills=250)
        tracker = PlainTracker()
        tracker.changed_tiles = 1
        with (
            patch("mine.Tracker", return_value=tracker),
            patch("mine.decision", return_value=(10, "drill", (0, 4), "测试钻头")),
            patch(
                "mine.scan",
                side_effect=[base, base, base, changed, changed, spent, spent] + [spent] * 33,
            ) as scanned,
        ):
            self.simulate(1)
        self.assertEqual(scanned.call_count, 7)
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.tap.assert_called_once()

    def test_local_animation_requires_three_stable_frames_and_payment(self):
        from dataclasses import replace

        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        changed = replace(base, cells={**base.cells, (0, 4): "."})
        paid = replace(changed, picks=base.picks - 1)
        tracker = PlainTracker()
        tracker.changed_tiles = 3
        with (
            patch("mine.Tracker", return_value=tracker),
            patch("mine.scan", side_effect=[base] * 3 + [changed] * 4 + [paid] * 40) as scanned,
        ):
            self.simulate_pick(1)
        self.assertEqual(scanned.call_count, 10)
        self.tap.assert_called_once()
        after = next(e for e in self.events() if e["event"] == "after")
        self.assertEqual(after["checks"], 7)

    def test_video_geometry_failure_rechecks_native_without_retapping(self):
        self.check_native_recheck("未定位到唯一深度线")

    def test_unknown_video_tool_rechecks_native_without_retapping(self):
        self.check_native_recheck("无法确定当前道具")

    def test_treasure_bar_rechecks_native_without_retapping(self):
        self.check_native_recheck("宝石矿边框已出现，未确认进度条")

    def test_delayed_treasure_bar_on_native_frames(self):
        from dataclasses import replace

        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        after = replace(base, cells={**base.cells, (0, 4): "R"}, picks=base.picks - 1,
                        treasure=(-1, 4, 2, 75), alarm=True)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.monotonic", side_effect=[0, 0, 0, 4, 4, 4.5]),
            patch("mine.scan", side_effect=[
                base, base, base, ValueError("宝石矿边框已出现，未确认进度条"), after, after
            ]),
        ):
            self.simulate_pick(1)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_missing_treasure_bar_stops_after_native_recheck(self):
        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        missing = ValueError("宝石矿边框已出现，未确认进度条")
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.monotonic", side_effect=range(0, 200, 4)),
            patch("mine.scan", side_effect=[base, base, missing, missing]),
            self.assertRaisesRegex(ValueError, "未确认进度条"),
        ):
            self.simulate_pick(1)
        self.tap.assert_called_once()
        self.assertEqual(self.frames.call_count, 2)

    def check_native_recheck(self, reason):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        after = replace(base, cells={**base.cells, (0, 4): "."}, picks=base.picks - 1)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.monotonic", side_effect=range(0, 200, 4)),
            patch("mine.scan", side_effect=[
                base, base, ValueError(reason), after, after
            ]),
        ):
            self.simulate_pick(1)
        self.assertEqual(self.frames.call_count, 3)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_native_inventory_disagreement_at_deadline(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = replace(scan(img), gold=1776)
        after = replace(base, cells={**base.cells, (0, 4): "."}, picks=base.picks - 1)
        missing = replace(after, picks=None)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.monotonic", side_effect=range(0, 200, 4)),
            patch("mine.scan", side_effect=[
                base, base, missing, missing, replace(after, gold=16), after, after
            ]),
        ):
            self.simulate_pick(1)
        self.assertEqual(self.frames.call_count, 4)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_tool_switch_retries_transient_inventory_gap(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        rows = ["...Y.C", "...YCc", ".C..Y_", "YyY.Wy", "wwW..W", "yy_Y.P", "wwyyWk"]
        cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        before = replace(
            base, cells=cells, hard=set(), picks=0, gold=108, drills=69, bombs=99,
            selected="pick", toolbar_picks=108, alarm=False, treasure=None,
            multiplier=1, cave_depth=None,
        )
        selected = replace(before, selected="bomb", toolbar_picks=None)
        hidden = replace(selected, gold=None)
        cleared = {**cells}
        for pos in (
            (-4, 4), (-3, 4), (-3, 5), (-2, 2), (-2, 5), (-1, 3), (-1, 5), (0, 4)
        ):
            cleared[pos] = "."
        after = replace(selected, cells=cleared, bombs=98)
        with (
            patch("mine.Tracker", PlainTracker),
            patch(
                "mine.scan",
                side_effect=[before, before, hidden, selected, selected, after, after],
            ) as scanned,
        ):
            self.simulate(1)
        events = self.events()
        self.assertEqual(scanned.call_count, 7)
        self.assertEqual(
            [e["kind"] for e in events if e["event"] == "tap"], ["tool", "mine"]
        )
        self.assertEqual(events[-1]["confirmed"], 1)

    def test_native_recheck_when_video_inventory_stays_missing(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        after = replace(base, cells={**base.cells, (0, 4): "."}, gold=base.gold - 1)
        missing = replace(after, gold=None)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.NATIVE_RECHECK_AFTER", 0, create=True),
            patch("mine.scan", side_effect=[base, base, missing, missing, after, after]),
        ):
            self.simulate_pick(1)
        self.assertEqual(self.frames.call_count, 3)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_video_rechecks_first_legible_inventory_after_overlay(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = replace(scan(img), picks=40)
        clean = replace(base, picks=39, cells={**base.cells, (0, 4): "."})
        hidden = replace(clean, picks=None)
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base, hidden, hidden, clean, clean]),
        ):
            self.simulate_pick(1)
        after = next(e for e in self.events() if e["event"] == "after")
        self.assertEqual(after["picks"], 39)
        self.assertEqual(after["checks"], 4)
        self.tap.assert_called_once()

    def test_video_inventory_still_uncertain_after_one_retry(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        changed = replace(base, cells={**base.cells, (0, 4): "."})
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[base, base] + [
                replace(changed, gold=n) for n in (910, 909, 908)
            ]),
        ):
            self.simulate_pick(1)
        after = next(e for e in self.events() if e["event"] == "after")
        self.assertIsNone(after["gold"])
        self.assertEqual(after["checks"], 3)
        self.tap.assert_called_once()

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

    def test_blast_scrolls_four_rows_and_refills_old_area(self):
        from dataclasses import replace

        base = scan(cv.imread(str(ROOT / "samples/now.png")))

        def frame(rows, bombs):
            cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
            return replace(base, selected="bomb", cells=cells, bombs=bombs, picks=0,
                           gold=1136, drills=85, hard=set())

        before = frame(["Y.....", "..YYYY", "Y...Yy", "yY.Cyy", "yY.Wyy", "pY.Wwy", "y_Ycyc"], 110)
        after = frame(["Y...Yy", ".....Y", "Y...Yc", "cY...W", "W..WYy", "cY.Yw_", "wyCc_y"], 109)
        pos = (-1, 2)
        self.assertTrue(mine.blast_cleared(before, after, pos))
        self.assertFalse(mine.blast_cleared(before, replace(after, bombs=110), pos))
        self.assertFalse(mine.blast_cleared(before, replace(after, bombs=None), pos))
        blocked = replace(after, cells={**after.cells, (-5, 0): "P"})
        self.assertFalse(mine.blast_cleared(before, blocked, pos))
        wrong = replace(after, cells={**after.cells, (-4, 5): "W", (-6, 0): "C"})
        self.assertFalse(mine.blast_cleared(before, wrong, pos))
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before] * 3 + [blocked] * 2 + [after] * 2),
        ):
            self.simulate(1)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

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

    def test_warning_is_rechecked_without_tapping_again(self):
        from dataclasses import replace

        before = scan(cv.imread(str(ROOT / "samples/now.png")))
        after = replace(before, cells={**before.cells, (0, 4): "."}, alarm=True)
        warning = ValueError("附近有宝藏提示遮挡矿区，等待画面恢复")
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before] * 3 + [warning, warning, after, after]),
        ):
            self.simulate_pick(1)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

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
        reasons = [e["reason"] for e in events if e["event"] == "plan"]
        self.assertIn("约 2 镐", reasons[0])
        self.assertIn("约 1 镐", reasons[1])
        self.assertEqual(
            [e["treasure"][-1] for e in events if e.get("treasure")], [75, 50, 0]
        )

    def test_rare_reward_after_normal_pick(self):
        self.frames.side_effect = [
            (ROOT / f"samples/{n}.png").read_bytes()
            for n in ("now", "now", "now", "yellow_diamond", "yellow_diamond", "fresh", "fresh")
        ]
        self.simulate_pick(1)
        events = self.events()
        self.assertEqual([e["kind"] for e in events if e["event"] == "tap"], ["mine", "dismiss"])
        self.assertEqual(events[-1]["confirmed"], 1)

    def test_rare_reward_preview_never_clicks(self):
        self.frames.return_value = (ROOT / "samples/yellow_diamond.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "奖励弹窗"):
            self.simulate(0)
        self.tap.assert_not_called()

    def test_reward_already_collected(self):
        self.frames.side_effect = [(ROOT / "samples/treasure.png").read_bytes()] * 3 + [
            (ROOT / "samples/after_jade.png").read_bytes()
        ] * 6
        self.simulate(1)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.assertTrue(any(e["event"] == "reward_cleared" for e in self.events()))

    def test_reward_still_visible_stops_without_retapping(self):
        self.frames.return_value = (ROOT / "samples/treasure.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "奖励弹窗"):
            self.simulate(1)
        self.tap.assert_called_once()
        failure = next(e for e in self.events() if e["event"] == "reward_timeout")
        self.assertTrue((self.folder / failure["crop"]).is_file())

    def test_unchanged_rock(self):
        self.frames.return_value = (ROOT / "samples/rock5.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "未确认"):
            self.simulate(1)
        self.tap.assert_called_once()

    def test_retry_video_after_mismatched_cell_changes(self):
        self.check_video_recovery(True)

    def test_video_recovery_still_requires_matching_board(self):
        self.check_video_recovery(False)

    def check_video_recovery(self, matches):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        base = scan(img)
        mismatch = replace(base, cells={**base.cells, (0, 3): "?"})
        after = replace(base, cells={**base.cells, (0, 4): ".", (0, 3): "Y"})
        end = replace(after, cells={**after.cells, (0, 3): "."})
        frames = [base] + [mismatch] * 3 + [base] * 2 + [after] * 2
        frames += ([after] if matches else [mismatch] * 3) + [end] * 2
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=frames),
            patch("mine.decision", side_effect=[
                (10, "pick", (0, 4), "第一步"), (10, "pick", (0, 3), "第二步")
            ]),
        ):
            self.simulate(2)
        self.assertEqual(self.tap.call_count, 2)
        self.assertEqual(self.frames.call_count, 5 if matches else 7)
        self.assertEqual(self.live.next.call_count, 6)
        self.assertEqual(self.events()[-1]["confirmed"], 2)
        self.assertEqual(any(e["event"] == "video_restored" for e in self.events()), matches)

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

    def offer_frame(self, name):
        offer = cv.imread(str(ROOT / f"samples/{name}_offer.png"))
        frame = cv.copyMakeBorder(offer, 395, 330, 0, 0, cv.BORDER_CONSTANT)
        return cv.imencode(".png", frame)[1].tobytes()

    def test_gold_offer_after_pick_enters_once(self):
        self.frames.side_effect = (
            [self.frames.return_value] * 3 + [self.offer_frame("gold")] * 2
            + [(ROOT / "samples/gold_mine.png").read_bytes()] * 2
        )
        self.simulate_pick(1)
        self.assertEqual(self.tap.call_count, 2)
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_super_offer_requires_matching_mine(self):
        self.frames.side_effect = [self.offer_frame("super")] * 2 + [
            (ROOT / "samples/gold_mine.png").read_bytes()
        ] * 32
        with self.assertRaisesRegex(ValueError, "未确认.*50"):
            self.simulate(1)
        self.tap.assert_called_once()

    def test_offer_rechecks_two_consecutive_frames_after_flicker(self):
        offer = self.offer_frame("gold")
        self.frames.side_effect = (
            [self.frames.return_value] * 3 + [offer, self.frames.return_value, offer, offer]
            + [(ROOT / "samples/gold_mine.png").read_bytes()] * 2
        )
        self.simulate_pick(1)
        self.assertEqual(self.frames.call_count, 9)
        self.assertEqual([e["kind"] for e in self.events() if e["event"] == "tap"], ["mine", "cave"])

    def test_disappeared_offer_does_not_click(self):
        self.frames.side_effect = [self.offer_frame("super")] + [self.frames.return_value] * 6
        with self.assertRaisesRegex(ValueError, "入口已变化"):
            self.simulate(1)
        self.tap.assert_not_called()

    def test_changed_offer_is_not_accepted(self):
        self.frames.side_effect = [self.offer_frame("gold"), self.offer_frame("super")]
        with self.assertRaisesRegex(ValueError, "入口已变化"):
            self.simulate(1)
        self.tap.assert_not_called()

    def test_high_offer_read_only(self):
        self.frames.return_value = self.offer_frame("gold")
        with self.assertRaisesRegex(ValueError, "黄金矿山.*5.*只读"):
            self.simulate(0)
        self.tap.assert_not_called()

    def test_silver_read_only(self):
        self.frames.return_value = (ROOT / "samples/goHere.png").read_bytes()
        with self.assertRaisesRegex(ValueError, "白银矿山"):
            self.simulate(0)
        self.tap.assert_not_called()

    def test_super_pick_reward_hides_multiplier_then_exits_once(self):
        from dataclasses import replace

        img = cv.imread(str(ROOT / "samples/now.png"))
        self.live.next.return_value = img
        normal = scan(img)
        cave = scan(cv.imread(str(ROOT / "samples/super_mine.png")))
        pos = (-1, 5)
        before = replace(cave, cells={**cave.cells, pos: "K"}, picks=2, gold=968)
        paid = replace(cave, cells={**cave.cells, pos: "."}, picks=52, gold=918)
        hidden = replace(paid, multiplier=1, cave_depth=None)
        # 视频漏读倍率，原生复查时仍有返回按钮，等待奖励动画结束后走正常退出流程。
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.scan", side_effect=[before, before, before, hidden, hidden,
                                            paid, paid, normal, normal]),
            patch("mine.cave_return_point", return_value=(10, 10)),
            patch("mine.exit_prompt", return_value=(20, 20)),
            patch("mine.RETURN_SETTLE", 0),
        ):
            self.simulate(1)
        events = self.events()
        self.assertEqual([e["kind"] for e in events if e["event"] == "tap"],
                         ["mine", "return", "confirm"])
        self.assertEqual([e["multiplier"] for e in events if e["event"] == "returned"], [50])
        self.assertEqual(events[-1]["confirmed"], 1)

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

    def test_scroll_when_pick_pickup_grants_picks_with_gold_cost(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))

        def frame(rows, picks, toolbar, gold):
            cells = {
                (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
            }
            return replace(
                board, cells=cells, hard=set(), picks=picks,
                toolbar_picks=toolbar, gold=gold, drills=69, bombs=99,
                selected="pick", alarm=False, treasure=None, multiplier=1,
                cave_depth=None,
            )

        before = frame(
            ["yCY...", "Y.....", "...CY.", "Y..YB.", "..YwY.", "YW_K..", "cc_yYY"],
            0, 121, 121,
        )
        after = frame(
            ["Y.....", "...CY.", "Y..YB.", "..YWY.", "YW....", "cC.YYY", "pyKycc"],
            3, 3, 120,
        )
        frames = [before] * 3 + [after] * 40
        with patch("mine.Tracker", PlainTracker), patch("mine.scan", side_effect=frames):
            self.simulate_pick(1, pos=(-1, 3))
        events = self.events()
        self.assertEqual(events[-1]["event"], "finish")
        self.assertEqual(events[-1]["confirmed"], 1)
        self.tap.assert_called_once()

    def test_scroll_when_header_pick_count_lags(self):
        from dataclasses import replace

        base = scan(cv.imread(str(ROOT / "samples/now.png")))

        def frame(rows, step):
            cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
            crop = cv.imread(str(ROOT / f"samples/scroll_pick_{step}.png"))
            b = replace(base, cells=cells, picks=1, gold=1169, hard=set())
            b.toolbar_picks = mine.read_toolbar_picks(crop, (80, 40))
            return b

        before = frame(["..YY..", ".YyC..", ".C_yY.", "Y_yyY.", "y_ccY.", "_yy_Y.", "ykp_cC"], 36)
        after = frame([".YyC..", ".C_yY.", "Y_yyY.", "y_cCY.", "_yY...", "ykP.CC", "ycpH_p"], 37)
        self.assertEqual((before.toolbar_picks, after.toolbar_picks), (2, 1))
        target = (-1, 4)
        self.assertFalse(mine.cleared_after_scroll(before, replace(after, toolbar_picks=2), target))
        blocked = replace(after, cells={**after.cells, (-2, 4): "Y"})
        self.assertFalse(mine.cleared_after_scroll(before, blocked, target))
        frames = [before] * 3 + [replace(after, toolbar_picks=2), after, after]
        with patch("mine.Tracker", PlainTracker), patch("mine.scan", side_effect=frames) as scanned:
            self.simulate_pick(1, pos=target)
        self.assertEqual(scanned.call_count, 6)
        self.tap.assert_called_once()
        self.assertEqual(self.events()[-1]["confirmed"], 1)

    def test_preview_retries_depth_line_until_stable_deadline(self):
        base = scan(cv.imread(str(ROOT / "samples/now.png")))
        with (
            patch("mine.Tracker", PlainTracker),
            patch("mine.monotonic", side_effect=[0, 3.8, 4.5]),
            patch("mine.scan", side_effect=[ValueError("未定位到唯一深度线"), base, base]),
        ):
            self.simulate(0)
        self.tap.assert_not_called()
        self.assertEqual(self.events()[-1]["event"], "finish")

    def test_scroll_above_line_replaces_target_with_soil(self):
        from dataclasses import replace

        board = scan(cv.imread(str(ROOT / "samples/now.png")))

        def frame(rows, gold):
            cells = {
                (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
            }
            return replace(board, cells=cells, gold=gold, picks=0, hard=set())

        before = frame(["YC.Y.Y", ".....C", "..C...", ".YcCC.", ".YywcY", "..Yw_y", "YY___y"], 4071)
        after = frame(["..C...", ".YcCC.", ".YYwCY", "...W.Y", "YY...Y", "c_Y.Wc", "yyyY_w"], 4070)
        # 只扣镐或只有画面变化都不足以跳过原坐标检查。
        noisy = replace(before, gold=4070, cells={**before.cells, (-6, 0): ".", (-5, 0): "Y", (-4, 0): "C"})
        unpaid = replace(after, gold=4071)
        frames = [before] * 3 + [noisy] * 2 + [unpaid] * 2 + [after] * 33
        with patch("mine.Tracker", PlainTracker), patch("mine.scan", side_effect=frames) as scanned:
            self.simulate_pick(1, pos=(-1, 2))
        self.assertEqual(scanned.call_count, 9)
        self.assertEqual(self.events()[-1]["confirmed"], 1)
        self.tap.assert_called_once()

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

    def test_high_mine_exit_resumes_only_remaining_steps(self):
        from dataclasses import replace

        empty = scan(cv.imread(str(ROOT / "samples/super_mine.png")))
        normal = scan(cv.imread(str(ROOT / "samples/now.png")))
        mined = replace(normal, cells={**normal.cells, (0, 4): "."}, picks=normal.picks - 1)
        # 空矿直接返回、最后一镐后返回、还有一步时返回。
        for rate, count, limit in ((5, 0, 1), (50, 1, 1), (50, 1, 2)):
            with self.subTest(rate=rate, limit=limit), TemporaryDirectory() as folder:
                self.folder = Path(folder)
                cave = replace(empty, multiplier=rate)
                start = replace(cave, cells={**cave.cells, (0, 1): "P"}) if count else cave
                frames = [start] * 3 + [cave] * (2 * count) + [normal] * 2
                frames += [mined] * (2 * (limit - count))
                with (
                    patch("history.LOGS", self.folder),
                    patch("mine.Tracker", PlainTracker),
                    patch("mine.scan", side_effect=frames),
                    patch("mine.cave_return_point", return_value=(10, 10)),
                    patch("mine.exit_prompt", return_value=(20, 20)),
                    patch("mine.RETURN_SETTLE", 0),
                ):
                    self.simulate(limit)
                events = self.events()
                self.assertEqual(
                    [e["kind"] for e in events if e["event"] == "tap"],
                    ["mine"] * count + ["return", "confirm"] + ["mine"] * (limit - count),
                )
                self.assertEqual(
                    [e["step"] for e in events if e["event"] == "confirmed"],
                    list(range(1, limit + 1)),
                )
                self.assertEqual(events[-1]["confirmed"], limit)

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
        from review import replay_entries

        before, plan, after = replay_entries(events)[0]
        self.assertEqual(before["multiplier"], 1)
        self.assertEqual(before["event"], "resumed")
        self.assertEqual(plan["step"], after["step"])
        self.assertEqual(returned["multiplier"], 2)
        self.assertEqual(events[-1]["confirmed"], 1)
