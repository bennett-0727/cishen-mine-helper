import unittest

import mine
from mine import (
    DIGITS,
    ROOT,
    Tracker,
    access_path,
    cave_exit,
    cave_return_point,
    classify,
    coverage,
    cv,
    decision,
    exit_prompt,
    find_treasure,
    np,
    pick_cost,
    plan,
    read_bombs,
    same_view,
    scan,
    silver_prompt,
)


def sample(name):
    return cv.imread(str(ROOT / "samples" / (name + ".png")))


class TestMine(unittest.TestCase):
    def test_reject(self):
        for img in [
            sample("info"),
            np.zeros((800, 400, 3), np.uint8),
            sample("now")[:900],
        ]:
            with self.assertRaises(ValueError):
                scan(img)

    def test_layout(self):
        for w, h, top, bottom in [
            (600, 1304, 0, 0),
            (720, 1565, 80, 50),
            (1080, 2347, -270, 0),
            (480, 1043, 0, 110),
        ]:
            a = cv.resize(sample("now"), (w, h))
            a = cv.copyMakeBorder(a[max(0, -top) :], max(0, top), bottom, 0, 0, 0)
            b = scan(a)
            self.assertEqual(b.cells[0, 4], "P")
            self.assertEqual(b.cells[0, 1], "p")
            self.assertEqual(b.cells[-1, 0], "W")
            x, y = b.point((0, 4))
            self.assertLess(
                abs(x - w * 835 / 1200) + abs(y - top - h * 1800 / 2608), w * 0.02
            )
            self.assertEqual(b.selected, "pick")

    def test_strategy(self):
        self.assertEqual(scan(sample("select")).selected, "bomb")
        self.assertEqual(scan(sample("stable")).selected, "bomb")
        self.assertEqual(scan(sample("second")).cells[-5, 0], "p")
        self.assertEqual(plan(scan(sample("second"))), ("pick", (-6, 0)))
        self.assertEqual(plan(scan(sample("fresh")))[0], "pick")

    def test_scroll(self):
        before = scan(sample("now"))
        after = scan(sample("stable"))
        self.assertFalse(same_view(before, after))
        self.assertEqual(after.cells[-2, 4], "P")
        self.assertEqual(scan(sample("drill")).selected, "drill")

    def test_priority(self):
        board = scan(sample("fresh"))
        board.cells = {(-1, 0): "W", (-2, 1): "P", (0, 3): "Y"}
        self.assertEqual(plan(board), ("pick", (-2, 1)))
        board.cells = {(-2, 1): ".", (-1, 1): "P", (0, 1): "P"}
        self.assertEqual(plan(board), ("drill", (-2, 1)))
        board.cells = {(-2, 1): ".", (-2, 0): "P", (-2, 2): "p"}
        self.assertEqual(plan(board), ("pick", (-2, 0)))

    def test_lamp_shadow(self):
        # 灯下/黄线下方的深色空格标为 "_"（不能放道具）；水泥格仍识别为暗水泥。
        for frame in ("1", "2"):
            self.assertEqual(classify(sample("lamp" + frame + "0")), "_")
            self.assertEqual(classify(sample("lamp" + frame + "4")), "c")

    def test_reward(self):
        b = scan(sample("replay5"))
        self.assertEqual(b.cells[-1, 1], "K")
        self.assertEqual(plan(b), ("pick", (-1, 1)))
        b.cells[-2, 2] = "W"
        self.assertEqual(plan(b), ("pick", (-1, 1)))
        b.cells[-2, 2] = "P"
        self.assertEqual(plan(b), ("pick", (-2, 2)))
        b.cells = {(-1, 1): "k", (0, 1): "Y"}
        self.assertEqual(plan(b), ("pick", (0, 1)))

    def test_cracked(self):
        before = scan(sample("replay16"))
        after = scan(sample("replay18"))
        self.assertEqual(before.cells[0, 2], "C")
        self.assertEqual(after.cells[0, 2], "D")
        self.assertFalse(same_view(before, after))
        self.assertEqual(plan(after), ("pick", (-1, 0)))

    def test_pair(self):
        b = scan(sample("pair"))
        self.assertEqual(b.cells[-6, 5], "w")
        self.assertEqual(plan(b), ("pick", (-1, 0)))
        b.cells[-1, 0] = "."
        self.assertEqual(plan(b), ("pick", (-6, 4)))
        b.cells[-6, 4] = "."
        b.cells[-6, 5] = "W"
        b.cells[-5, 4] = "K"
        self.assertEqual(plan(b), ("pick", (-5, 4)))

    def test_white_crack(self):
        before = scan(sample("stone7"))
        after = scan(sample("stone8"))
        self.assertEqual(before.cells[-1, 1], "W")
        self.assertEqual(after.cells[-1, 1], "S")
        self.assertFalse(same_view(before, after))
        # 去掉目标正下方的暗影空格，避免触发滚屏保护，单独验证裂纹补挖。
        after.cells[0, 1] = "y"
        self.assertEqual(plan(after), ("pick", (-1, 1)))

    def test_rescue_top_white_before_scroll(self):
        # 顶部三行的暗白石在滚屏前允许最多 3 镐开路抢救。
        b = scan(sample("stone8"))
        self.assertEqual(plan(b), ("pick", (-4, 4)))
        b.cells[-4, 4] = "W"
        self.assertEqual(plan(b), ("pick", (-4, 4)))

    def test_top_resource_before_lower_purple_path(self):
        # 顶部三行的亮资源优先收取，避免滚屏丢失；随后再为暗紫晶开路。
        b = scan(sample("now"))
        rows = [
            "YC....",
            "WC.CY.",
            "...YyY",
            "...Yyy",
            "...Cyp",
            "...Cw_",
            "YYYyyy",
        ]
        b.cells = {
            (i - 6, c): ch for i, row in enumerate(rows) for c, ch in enumerate(row)
        }
        b.hard = set()
        b.treasure = None
        b.alarm = False
        self.assertEqual(plan(b), ("pick", (-5, 0)))
        b.cells[-5, 0] = "."
        self.assertEqual(plan(b), ("pick", (-4, 5)))

    def test_purple_before_costly_top_white_rescue(self):
        # 底部一镐紫晶优先；不为需要两镐开路+采集的顶部暗白石推迟紫晶。
        b = scan(sample("now"))
        rows = [
            "c_y_C.",
            "y_c_Y.",
            "wwyY..",
            "y_Y..Y",
            "_yY.Cy",
            "_yY..W",
            "ywwPYy",
        ]
        b.cells = {
            (i - 6, c): ch for i, row in enumerate(rows) for c, ch in enumerate(row)
        }
        b.cells[-3, 1] = "c"
        b.hard = set()
        b.treasure = None
        b.alarm = False
        self.assertEqual(plan(b), ("pick", (0, 3)))

    def test_blue_crystal_lights_white_through_blank(self):
        # 蓝水晶旁边的暗空格把光传给右下角白石：应点蓝水晶，不点右侧无资源方块。
        b = scan(sample("now"))
        rows = [
            "......",
            "......",
            "......",
            "......",
            ".YC..Y",
            "YCBC..",
            "yy_wYY",
        ]
        b.cells = {
            (i - 6, c): ch for i, row in enumerate(rows) for c, ch in enumerate(row)
        }
        b.hard = set()
        b.treasure = None
        b.alarm = False
        self.assertEqual(plan(b), ("pick", (-1, 2)))
        self.assertEqual(access_path(b, (0, 3)), (1, (-1, 2)))

    def test_hard_white_lower_priority(self):
        b = scan(sample("fresh"))
        b.cells = {(-2, 2): "W", (-1, 2): "W", (0, 2): "Y"}
        b.hard = {(-2, 2)}
        b.treasure = None
        b.alarm = False
        self.assertEqual(plan(b), ("pick", (-1, 2)))

    def test_dark_empty_not_placeable(self):
        b = scan(sample("now"))
        b.cells = {(-3, 3): "_", (-2, 3): "P", (-1, 3): "P", (0, 0): "Y"}
        b.hard = set()
        self.assertNotEqual(plan(b)[0], "drill")
        b.cells[-3, 3] = "."
        self.assertEqual(plan(b), ("drill", (-3, 3)))

    def test_finish_purple(self):
        first = scan(sample("purple12"))
        last = scan(sample("purple13"))
        self.assertEqual(first.cells[-2, 3], "P")
        self.assertEqual(last.cells[-2, 3], "V")
        self.assertEqual(plan(last), ("pick", (-2, 3)))

    def test_two_white_opening(self):
        board = scan(sample("now"))
        board.cells = {(-2, 2): "Y", (-2, 3): "w", (-3, 2): "w", (0, 1): "Y"}
        self.assertEqual(plan(board), ("pick", (-2, 2)))

    def test_save_bomb(self):
        board = scan(sample("bomb_single"))
        self.assertEqual(decision(board, ())[1:3], ("pick", (0, 2)))
        self.assertNotEqual(plan(board)[0], "bomb")
        board.cells = {(-1, 1): ".", (-1, 0): "P", (-1, 2): "p"}
        self.assertEqual(decision(board, ())[1], "pick")

    def test_old_blasts_saved(self):
        self.assertEqual(plan(scan(sample("blast7")))[0], "drill")
        self.assertEqual(plan(scan(sample("blast8")))[0], "pick")

    def test_bomb_stock(self):
        for n, count in [
            ("now", 122),
            ("stable", 121),
            ("blast7", 115),
            ("blast8", 114),
            ("blast10", 113),
        ]:
            self.assertEqual(scan(sample(n)).bombs, count)

    def test_bomb_limits(self):
        b = scan(sample("fresh"))
        b.cells = {
            (-2, 2): ".",
            (-2, 1): "P",
            (-2, 3): "P",
            (-2, 0): "p",
            (-4, 2): "p",
            (-3, 2): "Y",
        }
        targets = [p for p, v in b.cells.items() if v in "Pp"]
        b.hard = set(targets)
        for stock in (None, 0, 10):
            b.bombs = stock
            self.assertEqual(plan(b)[0], "pick")
        b.bombs = 49
        b.picks = 10
        b.gold = 100
        b.drills = 12
        self.assertEqual(plan(b)[0], "bomb")
        b.gold = 4300
        b.drills = 261
        self.assertEqual(plan(b)[0], "pick")
        b.bombs = 120
        self.assertEqual(plan(b)[0], "bomb")
        b.hard.clear()
        self.assertEqual(plan(b)[0], "pick")
        b.hard.update(targets)
        b.cells.update({(-6, 1): ".", (-5, 1): "P", (-4, 1): "P"})
        # 钻头会先触发滚屏，先采相邻亮紫晶，点亮另一列的顶部紫晶。
        self.assertEqual(plan(b), ("pick", (-4, 1)))
        b.cells[-7, 0] = "Y"
        self.assertEqual(plan(b)[0], "drill")

    def test_shared_access(self):
        b = scan(sample("fresh"))
        b.cells = {(-2, 1): "p", (-2, 2): "Y", (-2, 3): "p"}
        b.hard = set()
        self.assertEqual(pick_cost(b, {(-2, 1), (-2, 3)}), 3)

    def test_count_boundaries(self):
        for value in (49, 50, 51, 60, 99):
            img = np.zeros((100, 130, 3), np.uint8)
            right = 93
            for n in reversed(str(value)):
                width = 10 if n == "1" else 18
                img[33:60, right - width : right] = cv.resize(
                    DIGITS[int(n)], (width, 27)
                )[:, :, None]
                right -= width + 3
            self.assertEqual(read_bombs(img, (24, 0), 157), value)
        self.assertIsNone(read_bombs(np.zeros_like(img), (24, 0), 157))

    def test_protect_top_before_hidden_gap_scroll(self):
        b = scan(sample("missed1"))
        self.assertEqual(b.cells[-6, 5], "w")
        # 禁用特殊道具，单独验证纯镐的滚屏抢救逻辑。
        self.assertEqual(decision(b, ())[1:3], ("pick", (-5, 5)))
        b.cells[-5, 5] = "."
        b.cells[-6, 5] = "W"
        self.assertEqual(decision(b, ())[1:3], ("pick", (-6, 5)))

    def test_open_path_to_upper_crystal(self):
        b = scan(sample("missed6"))
        # 空格可透光：右上亮 Y 一镐即可点亮被空格隔开的暗紫晶。
        self.assertEqual(plan(b), ("pick", (-3, 4)))
        self.assertEqual(access_path(b, (-5, 5)), (1, (-3, 4)))
        # 堵住透光空格后，仍按左侧逐格开路。
        b.cells[-4, 4] = "C"
        b.cells[-4, 5] = "C"
        self.assertEqual(plan(b), ("pick", (-4, 5)))
        b.cells[-4, 5] = "."
        b.cells[-5, 4] = "Y"
        self.assertEqual(plan(b), ("pick", (-5, 4)))

    def test_open_adjacent_white_before_scroll(self):
        b = scan(sample("missed9"))
        self.assertEqual(plan(b), ("pick", (-6, 4)))

    def test_no_diagonal_or_unknown_path(self):
        b = scan(sample("missed11"))
        b.cells = {(-5, 2): "p", (-4, 2): "?", (-3, 2): "Y", (0, 1): "Y"}
        self.assertEqual(plan(b), ("pick", (0, 1)))

    def test_blue_is_incidental(self):
        b = scan(sample("purple13"))
        self.assertEqual(b.cells[0, 2], "B")
        self.assertEqual(plan(b), ("pick", (-2, 3)))
        b.cells = {(-3, 1): "B", (0, 0): "Y"}
        self.assertEqual(plan(b), ("pick", (-3, 1)))
        b.cells[0, 0] = "W"
        self.assertEqual(plan(b), ("pick", (0, 0)))
        b.cells = {(-4, 1): "b", (-3, 1): "Y", (0, 0): "Y"}
        self.assertEqual(plan(b), ("pick", (0, 0)))

    def test_drill_white_column(self):
        # 纯白石或单紫晶列不再消耗钻头，改用镐头采集。
        b = scan(sample("column4"))
        self.assertEqual(plan(b), ("pick", (-1, 3)))
        self.assertEqual(decision(b, ("bomb",))[1], "pick")
        b.cells[-4, 3] = "K"
        self.assertEqual(plan(b), ("pick", (-4, 3)))

    def test_drill_cost(self):
        b = scan(sample("fresh"))
        b.cells = {(-3, 1): ".", (-2, 1): "P", (-1, 1): "P", (0, 3): "Y"}
        b.hard = {(-2, 1), (-1, 1)}
        b.drills = 5
        self.assertEqual(plan(b), ("pick", (-2, 1)))
        b.drills = 261
        self.assertEqual(plan(b), ("drill", (-3, 1)))
        b.cells[-1, 1] = "W"
        self.assertEqual(plan(b)[0], "pick")

    def test_depth_label_white(self):
        self.assertEqual(scan(sample("column11")).cells[-1, 0], "w")

    def test_inventory(self):
        for n, expected in [
            ("now", (2, 4353, 263, 122)),
            ("column4", (1, 4296, 261, 115)),
            ("blast10", (5, 4318, 261, 113)),
            ("fresh", (0, 4353, 262, 120)),
        ]:
            b = scan(sample(n))
            self.assertEqual((b.picks, b.gold, b.drills, b.bombs), expected, n)

    def test_scarce_drill(self):
        b = scan(sample("fresh"))
        b.cells = {(-3, 5): ".", (-2, 5): "P", (-1, 5): "P", (0, 0): "Y"}
        b.hard = {(-2, 5), (-1, 5)}
        b.drills = 5
        self.assertEqual(plan(b)[0], "pick")
        b.drills = 261
        self.assertEqual(plan(b)[0], "drill")

    def test_depth_pick_reward(self):
        b = scan(sample("depth10"))
        self.assertEqual(b.cells[-1, 0], "k")
        self.assertEqual(plan(b), ("pick", (-3, 1)))

    def test_opening_through_white_cement(self):
        b = scan(sample("depth9"))
        self.assertIn((-3, 1), b.hard)
        self.assertEqual(access_path(b, (-3, 0)), (1, (-4, 0)))
        # 去掉上方黄块，只剩水泥白石入口。
        b.cells = {(-3, 0): "w", (-3, 1): "W"}
        self.assertEqual(access_path(b, (-3, 0))[0], 2)

    def test_live_drill_choice(self):
        # 单紫晶加白石的列改用镐头，避免消耗钻头挖白石。
        b = scan(sample("depth5"))
        self.assertEqual(plan(b), ("pick", (-2, 5)))

    def test_open_route_avoids_scroll_on_tie(self):
        # 第 7 步后的真实局面：同成本入口 (-1,2) 与 (0,1) 并存。
        # (0,1) 与目标不同排不相邻且会滚屏，(0,1) 为远处同排入口，应改选上方 (-1,2)。
        b = scan(sample("now"))
        rows = [
            "..YC.Y",
            "...YCy",
            "...C??",
            ".C.Wcy",
            ".YYyy?",
            "..Yyyw",
            "YYypyy",
        ]
        b.cells = {
            (i - 6, c): ch for i, row in enumerate(rows) for c, ch in enumerate(row)
        }
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-1, 2)))
        # 正左右两侧入口仍优先于上方入口。
        self.assertEqual(plan(scan(sample("side10"))), ("pick", (0, 1)))

    def test_blue_edge(self):
        self.assertEqual(classify(sample("blue_edge")), "B")

    def test_silver_unshaded_rewards(self):
        for width in (480, 600, 720, 1080):
            img = cv.resize(sample("silver2"), (width, round(1304 * width / 600)))
            b = scan(img)
            self.assertTrue(b.silver)
            self.assertEqual(
                [b.cells[pos] for pos in [(-1, 0), (0, 2), (0, 5)]], ["P", "W", "P"]
            )
            self.assertEqual(b.cells[-1, 5], ".")
            for pos in [(-1, 0), (0, 5), (0, 2)]:
                self.assertEqual(plan(b), ("pick", pos))
                b.cells[pos] = "."

    def test_silver_requires_full_offer(self):
        img = sample("goHere")
        self.assertIsNotNone(silver_prompt(img))
        for top, bottom in [(440, 490), (800, 865), (870, 945)]:
            partial = img.copy()
            partial[top:bottom] = 0
            self.assertIsNone(silver_prompt(partial))

    def test_silver_side_opening(self):
        self.assertEqual(plan(scan(sample("side10"))), ("pick", (0, 1)))
        self.assertEqual(plan(scan(sample("side7"))), ("pick", (-3, 5)))

    def test_side_route_ties(self):
        b = scan(sample("side10"))
        b.cells = {(-2, 2): "p", (-3, 2): "Y", (-2, 3): "Y", (-1, 2): "Y"}
        self.assertEqual(plan(b), ("pick", (-2, 3)))
        b.cells[-2, 3] = "C"
        self.assertNotEqual(plan(b)[1], (-2, 3))
        b.cells[-2, 3] = "Y"
        b.cells[-3, 1] = "k"
        self.assertEqual(plan(b), ("pick", (-3, 2)))

    def test_side_does_not_force_scroll(self):
        b = scan(sample("side10"))
        b.cells = {(-6, 0): "P", (-1, 2): "Y", (0, 2): "w", (0, 1): "Y"}
        self.assertEqual(access_path(b, (0, 2)), (1, (-1, 2)))

    def test_lamp_glow_ignored_in_quiet_metric(self):
        base = np.full((80, 80, 3), 100, np.uint8)
        glow = base.copy()
        glow[20:70, 33:70] = (0, 0, 255)
        self.assertFalse(mine._tile_moved(glow, base, True))
        self.assertTrue(mine._tile_moved(glow, base, False))
        center = base.copy()
        center[30:50, 20:32] = (0, 255, 0)
        self.assertTrue(mine._tile_moved(center, base, True))

    def test_cave_disables_special(self):
        b = scan(sample("fresh"))
        b.cells = {(-3, 1): ".", (-2, 1): "P", (-1, 1): "P", (0, 3): "Y"}
        b.hard = {(-2, 1)}
        self.assertEqual(decision(b, ("drill", "bomb"))[1:3], ("drill", (-3, 1)))
        b.multiplier = 2
        self.assertEqual(decision(b, ("drill", "bomb"))[1], "pick")

    def test_drill_coverage(self):
        b = scan(sample("fresh"))
        b.cells = {
            (-3, 2): "P",
            (-2, 2): ".",
            (-1, 2): "P",
            (0, 2): "W",
            (0, 1): "P",
            (0, 3): "P",
            (-2, 1): "Y",
        }
        self.assertEqual(
            set(coverage(b.cells, "drill", (-2, 2))),
            {(-3, 2), (-2, 2), (-1, 2), (0, 2), (0, 1), (0, 3)},
        )

    def test_treasure_4x4(self):
        img = sample("rock5")
        b = scan(img)
        scale = 80 / b.pitch
        x, y = round(b.center * scale) + 80, round(b.line * scale) - 80
        tile = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)[
            y : y + 160, x : x + 160
        ]
        region = np.zeros((640, 480, 3), np.uint8)
        region[240:560, 80:400] = cv.resize(tile, (320, 320))
        self.assertEqual(find_treasure(region, 6), (-3, 1, 4, 50))

    def test_revealed_treasure_3x3(self):
        b = scan(sample("revealed3"))
        self.assertTrue(b.alarm)
        self.assertEqual(b.treasure, (-2, 0, 3, 0))
        self.assertEqual(decision(b)[1:3], ("pick", (-1, 1)))
        self.assertEqual(decision(b)[3], "采集3×3宝石")
        self.assertIsNone(scan(sample("alert")).treasure)

    def test_flying_reward_not_treasure(self):
        # 挖紫晶的奖励飞溅（紫/金色块）颜色和边缘都很丰富，但没有木框，不能当成露出的宝石矿。
        region = cv.imread(str(ROOT / "samples/revealed_flying.png"))
        self.assertIsNone(find_treasure(region, 6))

    def test_video_ignores_progress_jitter(self):
        a = scan(sample("rock4"))
        b = scan(sample("rock5"))
        self.assertFalse(same_view(a, b))
        self.assertTrue(same_view(a, b, ignore_progress=True))

    def test_cave_badge(self):
        for n, depth in (("silver2", 99), ("side7", 95), ("side10", 95)):
            b = scan(sample(n))
            self.assertEqual(b.multiplier, 2, n)
            self.assertEqual(b.cave_depth, depth, n)
            self.assertTrue(b.silver)
        normal = scan(sample("now"))
        self.assertEqual(normal.multiplier, 1)
        self.assertIsNone(normal.cave_depth)

    def test_exit_prompt(self):
        point = exit_prompt(sample("exit_dialog"))
        self.assertIsNotNone(point)
        self.assertLess(abs(point[0] - 401), 8)
        self.assertLess(abs(point[1] - 794), 8)
        for n in ("now", "silver2", "goHere", "after_jade"):
            self.assertIsNone(exit_prompt(sample(n)), n)

    def test_cave_return_button(self):
        point = cave_return_point(sample("silver2"))
        self.assertLess(abs(point[0] - 168), 6)
        self.assertLess(abs(point[1] - 1246), 6)
        self.assertIsNone(cave_return_point(sample("now")))

    def test_cave_exit_policy(self):
        b = scan(sample("silver2"))
        self.assertEqual(cave_exit(b), (False, ""))
        b.cave_depth = 6
        self.assertTrue(cave_exit(b)[0])
        b.cave_depth = 7
        self.assertFalse(cave_exit(b)[0])
        b.cave_depth = 99
        b.alarm = True
        self.assertFalse(cave_exit(b)[0])
        b.alarm = False
        b.treasure = (-1, 1, 2, 50)
        self.assertFalse(cave_exit(b)[0])
        b.treasure = None
        b.picks, b.gold = 0, 1
        self.assertTrue(cave_exit(b)[0])
        b.picks, b.gold = 6, 4290
        board = scan(sample("silver2"))
        board.cells = {(-1, 0): "W"}
        self.assertTrue(cave_exit(board)[0])
        board.cells = {(-1, 0): "P"}
        self.assertFalse(cave_exit(board)[0])
        board.cells = {}
        self.assertTrue(cave_exit(board)[0])


class TrackerTests(unittest.TestCase):
    def assert_board(self, got, want, label=""):
        self.assertEqual(got.cells, want.cells, label)
        self.assertEqual(got.hard, want.hard, label)
        self.assertEqual(got.selected, want.selected, label)
        self.assertEqual(set(got.tools), set(want.tools), label)
        for key in got.tools:
            for i, j in zip(got.tools[key], want.tools[key]):
                self.assertLess(abs(i - j), want.pitch * 0.15, label + key)
        self.assertEqual(got.alarm, want.alarm, label)
        self.assertEqual(got.treasure, want.treasure, label)
        self.assertEqual(got.multiplier, want.multiplier, label)
        self.assertEqual(got.cave_depth, want.cave_depth, label)
        for key in ("picks", "gold", "drills", "bombs"):
            self.assertEqual(getattr(got, key), getattr(want, key), label + key)
        self.assertLess(
            abs(got.pitch - want.pitch), want.pitch * 0.04, label + "pitch"
        )
        self.assertLess(
            abs(got.center - want.center), want.pitch * 0.15, label + "center"
        )
        self.assertLess(abs(got.line - want.line), want.pitch * 0.05, label + "line")

    def test_incremental_matches_full_scan(self):
        pairs = [
            ("now", "now"),
            ("now", "fresh"),
            ("fresh", "now"),
            ("now", "goHere"),
            ("goHere", "silver"),
            ("silver", "silver2"),
            ("silver2", "side10"),
            ("side10", "silver"),
            ("rock4", "rock5"),
            ("rock5", "treasure"),
            ("treasure", "after_jade"),
            ("missed1", "missed6"),
            ("column4", "depth5"),
        ]
        for first, second in pairs:
            tracker = Tracker()
            try:
                tracker.scan(sample(first))
            except (ValueError, mine.CaveHint):
                pass
            got = got_error = want = want_error = None
            try:
                got = tracker.scan(sample(second))
            except (ValueError, mine.CaveHint) as exc:
                got_error = exc
            try:
                want = scan(sample(second))
            except (ValueError, mine.CaveHint) as exc:
                want_error = exc
            label = f"{first}->{second}"
            if want_error is not None:
                self.assertIs(type(got_error), type(want_error), label)
                continue
            self.assertIsNone(got_error, label)
            self.assert_board(got, want, label)

    def test_cached_and_diff_modes(self):
        tracker = Tracker()
        base = sample("now")
        self.assertEqual(
            tracker.summary()["modes"], {"full": 0, "diff": 0, "cached": 0}
        )
        board = tracker.scan(base)
        self.assertEqual(tracker.mode, "full")
        board.cells[(0, 0)] = "?"
        board.alarm = True
        again = tracker.scan(base)
        self.assertEqual(tracker.mode, "cached")
        expected = scan(base)
        self.assertEqual(again.cells, expected.cells)
        self.assertEqual(again.alarm, expected.alarm)
        x, y = expected.point((0, 3))
        changed = base.copy()
        changed[y - 8 : y + 8, x - 8 : x + 8] = (0, 0, 255)
        tracker.scan(changed)
        self.assertEqual(tracker.mode, "diff")
        self.assertEqual(tracker.changed_tiles, 1)
        summary = tracker.summary()
        self.assertEqual(summary["modes"], {"full": 1, "diff": 1, "cached": 1})
        self.assertEqual(set(summary["avg_ms"]), {"full", "diff", "cached"})
        self.assertEqual(summary["fallbacks"], {})
        with self.assertRaises(ValueError):
            tracker.scan(np.zeros_like(base))
        self.assertEqual(tracker.summary()["fallbacks"].get("line"), 1)

    def test_decor_animation_ignored(self):
        tracker = Tracker()
        base = sample("now")
        expected = scan(base)
        tracker.scan(base)
        geom = tracker.geom
        scale = geom["scale"]
        h, w = base.shape[:2]
        animated = base.copy()
        for x0, y0, x1, y1 in mine._decor_boxes(geom):
            ox0, oy0 = max(0, int(x0 / scale) + 3), max(0, int(y0 / scale) + 3)
            ox1, oy1 = min(w, int(x1 / scale) - 3), min(h, int(y1 / scale) - 3)
            if ox1 > ox0 and oy1 > oy0:
                animated[oy0:oy1, ox0:ox1] = (0, 0, 255)
        tracker.scan(animated)
        self.assertEqual(tracker.mode, "cached")
        x, y = expected.point((0, 3))
        changed = base.copy()
        changed[y - 8 : y + 8, x - 8 : x + 8] = (0, 0, 255)
        tracker.scan(changed)
        self.assertEqual(tracker.mode, "diff")
