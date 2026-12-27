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
    cave_prompt,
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
        self.assertEqual(plan(board), ("pick", (-1, 1)))
        board.hard = {(-1, 1), (0, 1)}
        self.assertEqual(plan(board), ("drill", (-2, 1)))
        board.hard.clear()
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

    def test_cement_pick_keeps_two_hit_cost(self):
        tile = sample("cement_pick")
        self.assertEqual(classify(tile), "H")
        self.assertEqual(classify(cv.convertScaleAbs(tile, alpha=0.45)), "h")
        b = scan(sample("now"))
        b.cells = {(-1, 0): "H", (0, 0): "p", (0, 1): "Y"}
        b.hard = set()
        self.assertEqual(access_path(b, (0, 0)), (1, (0, 1)))
        b.cells[0, 0] = "y"
        self.assertEqual(plan(b), ("pick", (0, 1)))

    def test_cement_chest_cracks_then_opens(self):
        # 水泥底宝箱与水泥同需两镐：完整时按两镐计价，首镐敲裂后补一镐开启。
        board = scan(sample("chest_cement_board"))
        self.assertEqual(board.cells[-2, 4], "X")
        self.assertIn((-2, 4), board.hard)
        self.assertEqual(classify(sample("chest_cement_intact")), "X")
        self.assertEqual(classify(sample("chest_cement_cracked")), "Z")
        b = scan(sample("now"))
        b.cells = {(-2, 4): "Z", (-1, 0): "Y"}
        b.hard = set()
        self.assertEqual(decision(b)[1:], ("pick", (-2, 4), "补一镐采集宝箱"))

    def test_bottom_left_purple_crack(self):
        # 实机第 9 步：黄线下左侧水泥紫晶被敲裂，矿石图案仍然清晰。
        self.assertEqual(classify(sample("purple_cement_before")), "P")
        self.assertEqual(classify(sample("purple_cement_after")), "V")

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

    def test_rescue_white_through_another_white(self):
        b = scan(sample("now"))
        rows = ["..C...", ".YcCC.", ".YYwCY", "...W.Y", "YY...Y", "c_Y.Wc", "yyyY_w"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = {(-3, 3)}
        self.assertEqual(plan(b), ("pick", (-3, 3)))

    def test_advance_avoids_cement_at_equal_total_cost(self):
        b = scan(sample("now"))
        rows = ["...YY.", "YY..C.", "yC....", "YYC.CC", "......", "YYYC.Y", "yyycCc"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        self.assertEqual(plan(b), ("pick", (-1, 2)))
        b.cells[0, 4] = "D"
        self.assertEqual(plan(b), ("pick", (0, 4)))
        b.cells[0, 4] = "C"
        for c in range(3):
            b.cells[0, c] = "c"
        self.assertEqual(plan(b), ("pick", (0, 4)))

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
        b.hard = {(-2, 3), (-1, 3)}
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
        # 第 5 列上下两块白石经暗空格相连，先采白石可省下第 3 列黄土。
        self.assertEqual(decision(board, ())[1:3], ("pick", (-2, 4)))
        self.assertNotEqual(plan(board)[0], "bomb")
        board.cells[-2, 4] = "Y"
        self.assertEqual(decision(board, ())[1:3], ("pick", (0, 2)))
        board.cells = {(-1, 1): ".", (-1, 0): "P", (-1, 2): "p"}
        self.assertEqual(decision(board, ())[1], "pick")

    def test_old_blasts_saved(self):
        self.assertEqual(plan(scan(sample("blast7")))[0], "pick")
        self.assertEqual(plan(scan(sample("blast8")))[0], "pick")

    def test_gold_count_compressed_video(self):
        self.assertEqual(mine.read_inventory_number(sample("gold2138")), 2138)

    def test_drill_count_compressed_video(self):
        self.assertEqual(mine.read_inventory_number(sample("drills239")), 239)
        self.assertIsNone(mine.read_inventory_number(np.zeros((28, 42, 3), np.uint8)))

    def test_bomb_count_111_with_toolbar_glare(self):
        self.assertEqual(read_bombs(sample("bombs111"), (24, -26), 157), 111)

    def test_cracked_bomb_pickup(self):
        self.assertEqual(classify(sample("bomb_cement_99")), "A")
        cracked = classify(sample("bomb_cement_100"))
        self.assertEqual(cracked, "F")
        b = scan(sample("now"))
        b.cells = {(-2, 0): cracked, (-1, 0): "W", (0, 0): "Y"}
        self.assertEqual(decision(b)[1:], ("pick", (-2, 0), "补一镐采集炸药补给"))

    def test_cracked_drill_pickup(self):
        self.assertEqual(classify(sample("drill_cement_42")), "J")
        self.assertEqual(classify(sample("drill_cement_43")), "G")
        b = scan(sample("now"))
        b.cells = {(-3, 5): "G", (-3, 2): "W", (-1, 0): "Y"}
        b.hard = set()
        self.assertEqual(decision(b)[1:], ("pick", (-3, 5), "补一镐采集钻头补给"))
        b.cells[-3, 2] = "P"
        self.assertEqual(plan(b), ("pick", (-3, 2)))

    def test_tool_pickups(self):
        b = scan(sample("now"))
        b.hard = set()
        for name, label in (("bomb", "A"), ("drill", "J")):
            tile = sample(name + "_drop")
            self.assertEqual(classify(tile), label)
            self.assertEqual(classify(cv.convertScaleAbs(tile, alpha=0.4)), label.lower())
            b.cells = {(-1, 1): label, (0, 1): "W"}
            self.assertEqual(plan(b), ("pick", (-1, 1)))
            b.cells = {(-1, 1): label.lower(), (-1, 2): "Y", (0, 4): "Y"}
            self.assertEqual(plan(b), ("pick", (-1, 2)))
            b.cells[-1, 2] = "C"
            self.assertEqual(plan(b), ("pick", (0, 4)))

    def test_scroll_above_second_row(self):
        from dataclasses import replace

        b = scan(sample("now"))
        before = ["Y....Y", "yCYC..", "cY.Y.Y", "yY....", "_W.C.Y", "_cYY..", "_yyyCY"]
        after = ["yCYC..", "cY.Y.Y", "YY....", "...C.Y", ".CYY..", ".YyyCY", "Cyyypy"]
        b.cells = {(r,c):v for r,row in enumerate(before,-6) for c,v in enumerate(row)}
        cells = {(r,c):v for r,row in enumerate(after,-6) for c,v in enumerate(row)}
        self.assertTrue(mine.cleared_after_scroll(b, replace(b, cells=cells, picks=b.picks-1), (-2, 1)))
        self.assertFalse(mine.cleared_after_scroll(b, replace(b, cells=cells), (-2, 1)))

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
        # 钻头和炸药覆盖的顶部紫晶不同，滚屏前均须先保住未覆盖的资源。
        self.assertEqual(decision(b, ("drill",))[1:3], ("pick", (-4, 1)))
        self.assertEqual(plan(b), ("pick", (-5, 1)))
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

    def test_collect_pick_on_equal_length_purple_route(self):
        b = scan(sample("now"))
        rows = [".Y..C_", "...Yyy", "..Yy_y", ".CYyyy", "...Cyy", "C..Yyp", "_CKwpy"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (0, 2)))
        # 镐头换成普通黄土时，仍优先上方的紫晶。
        b.cells[0, 2] = "Y"
        self.assertEqual(plan(b), ("pick", (-1, 3)))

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

    def test_one_pick_opens_multiple_resources_across_gap(self):
        # 第 23 步：左下白石与隔着两个空格的右上白石同一镐点亮。
        b = scan(sample("now"))
        rows = ["Y..C..", "Y.YYC.", "Y.Y...", "Y.YYYC", "..Yw_y", ".Y__yc", "Ywc_yy"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-1, 1)))
        self.assertIn("多块白石", decision(b)[3])
        b.cells[-2, 3] = "k"
        self.assertIn("白石和镐头", decision(b)[3])
        b.cells[-1, 2] = "?"
        self.assertNotIn("白石和镐头", decision(b)[3])

    def test_collect_white_to_light_pick_across_gap(self):
        # 第 71 步：挖白石也能通过暗空格点亮镐头，无需先挖普通黄土。
        b = scan(sample("now"))
        rows = ["Y..Y.Y", "Y.YY..", "C.YY.Y", "Y.....", "W.WWY.", "W.C__Y", "cYwkyw"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-2, 3)))

    def test_open_adjacent_white_before_scroll(self):
        b = scan(sample("missed9"))
        self.assertEqual(plan(b), ("pick", (-6, 4)))

    def test_no_diagonal_or_unknown_path(self):
        b = scan(sample("missed11"))
        b.cells = {(-5, 2): "p", (-4, 2): "?", (-3, 2): "Y", (0, 1): "Y"}
        self.assertEqual(plan(b), ("pick", (0, 1)))

    def test_chest_light_and_shadow(self):
        self.assertEqual(scan(sample("now")).cells[0, 5], "x")
        self.assertEqual(scan(sample("fresh")).cells[-6, 5], "X")

    def test_chest_is_incidental(self):
        b = scan(sample("now"))
        b.cells = {(-2, 5): "X", (0, 3): "Y"}
        self.assertEqual(plan(b), ("pick", (-2, 5)))
        b.cells[0, 3] = "P"
        self.assertEqual(plan(b), ("pick", (0, 3)))
        # 暗宝箱不专门开路，仍选底行推进。
        b.cells = {(-2, 5): "x", (-2, 4): "Y", (0, 3): "Y"}
        self.assertEqual(plan(b), ("pick", (0, 3)))

    def test_rescue_top_pick_and_white_with_shared_route(self):
        # 第 31 步：两镐点亮顶部镐头，拿镐头后可接着收相邻白石。
        b = scan(sample("now"))
        rows = ["cC.Y.Y", "c_Y...", "kyyY..", "wyyC..", "_c_yY.", "y_yyY.", "y_ccyY"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-5, 2)))
        b.cells[0, 5] = "P"
        self.assertEqual(plan(b), ("pick", (0, 5)))
        b.cells[0, 5] = "Y"
        b.cells[-3, 0] = "y"
        self.assertEqual(plan(b), ("pick", (0, 5)))

    def test_save_lit_chest_before_bottom_white_scroll(self):
        # 第 76 步挖底行白石后，亮宝箱被下一次滚屏卷走。
        b = scan(sample("now"))
        rows = [".CYYY.", "..CyXY", "..YY.C", "C.....", "...CY.", ".CByC.", "Cw_y_W"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-5, 4)))
        b.cells[-5, 4] = "x"
        self.assertEqual(plan(b), ("pick", (0, 5)))
        b.cells[-5, 4] = "X"
        b.cells[0, 5] = "P"
        self.assertEqual(plan(b), ("pick", (0, 5)))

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

    def test_open_drill_column_with_one_pick_instead_of_two(self):
        # 第 73 步：第 2 列没有亮空格，顶端黄土一镐就能给钻头腾出位置。
        b = scan(sample("now"))
        rows = ["YY...C", "cyYY..", "yyYYC.", "wC....", "cyC..Y", "y_cY.W", "pcwcC_"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = {(-1, 5), (0, 0)}
        b.picks, b.gold, b.drills, b.bombs = 0, 1411, 106, 111
        self.assertEqual(decision(b, ())[1:3], ("pick", (-3, 1)))
        # 原本省五镐，扣除开路成本后只省四镐，不提前开路。
        self.assertEqual(plan(b), ("pick", (-3, 1)))
        b.hard.add((0, 2))
        self.assertEqual(plan(b), ("pick", (-6, 1)))
        b.drills = 1
        self.assertEqual(plan(b), ("pick", (-3, 1)))
        b.drills = 106
        b.cells[-6, 1] = "."
        self.assertEqual(plan(b), ("drill", (-6, 1)))

    def test_drill_minimum_savings(self):
        self.assertEqual(mine.drill_threshold(3, 2), 4)
        self.assertEqual(mine.drill_threshold(3, 1), 5)
        self.assertEqual(mine.drill_threshold(6, 2), 6)
        self.assertEqual(mine.drill_threshold(6, 1), 7)

    def test_drill_white_column(self):
        # 纯白石列不消耗钻头。
        b = scan(sample("column4"))
        self.assertEqual(plan(b), ("pick", (-1, 3)))
        self.assertEqual(decision(b, ("bomb",))[1], "pick")
        b.cells[-4, 3] = "K"
        self.assertEqual(plan(b), ("pick", (-4, 3)))

    def test_mixed_drill_needs_real_savings(self):
        b = scan(sample("fresh"))
        rows = ["......", "......", "......", "......", "HH.YY.", "YYY.CC", "pwwYyw"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.drills, b.bombs, b.gold = 244, 121, 3926
        b.hard = set()
        self.assertEqual(plan(b)[0], "pick")
        b.hard.add((0, 0))
        self.assertEqual(plan(b), ("drill", (-3, 1)))
        self.assertIn("门槛 5 镐", decision(b)[3])
        b.cells[0, 2] = "y"
        self.assertEqual(plan(b)[0], "pick")
        b.cells[0, 2] = "w"
        for stock in (0, None, 5):
            b.drills = stock
            self.assertEqual(plan(b)[0], "pick")

    def test_bottom_blast_protects_fourth_row_pick(self):
        b = scan(sample("now"))
        rows = ["CY.C.Y", "YYC..Y", "....Y_", ".CK.Cw", "YcW.Pc", "yyC.Pw", "_yyYc_"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.picks, b.gold, b.drills, b.bombs = 0, 1550, 114, 113
        b.hard = {(-2, 4)}
        self.assertEqual(plan(b), ("pick", (-3, 2)))
        b.cells[-3, 2] = "."
        self.assertEqual(plan(b), ("bomb", (-1, 3)))

    def test_dense_blast_beats_partial_drill(self):
        b = scan(sample("fresh"))
        rows = ["..Y...", ".C..YY", "....Yy", "CYY.Yc", "_cP.Wy", "_wW.Yp", "ywpW_k"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.drills, b.bombs, b.gold = 242, 121, 3850
        self.assertEqual(plan(b), ("bomb", (-1, 3)))
        self.assertIn("7 镐", decision(b)[3])
        self.assertEqual(decision(b, ("drill",))[1], "drill")
        for stock in (None, 0, 10):
            b.bombs = stock
            self.assertEqual(plan(b)[0], "drill")
        b.bombs, b.multiplier = 121, 2
        self.assertEqual(plan(b)[0], "pick")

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

    def test_depth_label_purple(self):
        self.assertEqual(classify(sample("depth_purple"), near_depth=True), "P")
        self.assertEqual(classify(sample("dark_depth_purple"), near_depth=True), "p")

    def test_shadow_purple_behind_depth_digits(self):
        tile = sample("depth_purple_33987")
        self.assertEqual(classify(tile, near_depth=True), "p")
        gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
        self.assertNotEqual(classify(cv.cvtColor(gray, cv.COLOR_GRAY2BGR), near_depth=True), "p")

    def test_depth_label_white_crack(self):
        self.assertEqual(classify(sample("depth_white"), near_depth=True), "W")
        self.assertEqual(classify(sample("depth_white_crack"), near_depth=True), "S")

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
        # 水泥紫晶两镐、白石一镐、共用入口一镐，未达到单紫晶的五镐门槛。
        b = scan(sample("depth5"))
        self.assertEqual(plan(b), ("pick", (-2, 5)))
        self.assertEqual(decision(b, ())[1:3], ("pick", (-2, 5)))

    def test_advance_opens_soil_toward_shadow_resource(self):
        # 第 21 步底行三处都能一镐推进，第 4 列可同时向左点亮通往白石的黄土。
        b = scan(sample("now"))
        rows = ["..Y..C", "...C.Y", ".CYY.C", ".YY..Y", ".YY.Y.", "CyY...", "wyyYYY"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (0, 3)))
        b.cells[0, 2] = "?"
        self.assertEqual(plan(b), ("pick", (0, 5)))
        b.cells[0, 2] = "y"
        b.cells[0, 5] = "P"
        self.assertEqual(plan(b), ("pick", (0, 5)))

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

    def test_gold_mine_direct_purple(self):
        b = scan(sample("gold_mine"))
        self.assertEqual((b.multiplier, b.cave_depth), (5, 99))
        for pos in [(-1, 0), (-1, 1)]:
            self.assertFalse(cave_exit(b)[0])
            self.assertEqual(plan(b), ("pick", pos))
            b.cells[pos] = "."
        b.cells[0, 1] = "p"
        self.assertTrue(cave_exit(b)[0])
        with self.assertRaisesRegex(ValueError, "直接采集"):
            decision(b)

    def test_other_high_multipliers_follow_super_policy(self):
        b = scan(sample("gold_mine"))
        for rate in (6, 10, 100):
            b.multiplier = rate
            b.cells = {(-1, 0): "W", (-1, 1): "p"}
            self.assertTrue(cave_exit(b)[0])
            with self.assertRaisesRegex(ValueError, "直接采集"):
                decision(b)
            b.cells[0, 1] = "P"
            b.picks, b.gold = 0, rate
            self.assertFalse(cave_exit(b)[0])
            self.assertEqual(plan(b), ("pick", (0, 1)))
            b.gold -= 1
            self.assertTrue(cave_exit(b)[0])

    def test_gold_mine_background(self):
        b = scan(sample("gold_mine"))
        self.assertTrue(all(v == "." for (r, c), v in b.cells.items() if r < -1))
        self.assertEqual([b.cells[-1, c] for c in range(6)], list("PP.Y.W"))
        self.assertEqual([b.cells[0, c] for c in range(6)], list("YYYWYW"))

    def test_super_mine_red_background(self):
        img = sample("super_mine")
        tracker = Tracker()
        for b in (scan(img), tracker.scan(img), tracker.scan(img)):
            self.assertEqual((b.multiplier, b.cave_depth), (50, 99))
            self.assertTrue(all(v == "." for (r, c), v in b.cells.items() if r < -1))
            self.assertEqual([b.cells[-1, c] for c in range(6)], list("WYCYYY"))
            self.assertEqual([b.cells[0, c] for c in range(6)], list("CYCYYY"))

    def test_super_mine_shadow_soil_stays_dark(self):
        for name in ("super_soil_2", "super_soil_3"):
            tile = sample(name)
            self.assertEqual(classify(tile, multiplier=50), "y")
        # 视频压缩会让蓝绿分量之差在 11 和 12 间浮动。
        for color in ((18, 29, 44), (17, 29, 44)):
            tile = np.full((80, 80, 3), color, np.uint8)
            self.assertEqual(classify(tile, multiplier=50), "y")

    def test_super_mine_high_cost_uses_gold_when_short(self):
        from dataclasses import replace

        before = replace(scan(sample("super_mine")), selected="pick", picks=1, gold=1018)
        after = replace(before, gold=968)
        self.assertTrue(mine.confirmed_cost(before, after))
        self.assertFalse(mine.confirmed_cost(before, replace(after, gold=969)))
        self.assertFalse(mine.confirmed_cost(before, replace(after, picks=0)))
        self.assertFalse(mine.confirmed_cost(replace(before, picks=None), after))
        self.assertFalse(mine.confirmed_cost(replace(before, picks=51), replace(after, picks=51)))

    def test_pickup_reward_can_change_picks_when_short(self):
        from dataclasses import replace

        # 普通镐耗尽时回收镐头：金镐扣 1，同时普通镐获得返还，仍算已扣镐。
        before = replace(scan(sample("now")), selected="pick", picks=0, gold=121)
        after = replace(before, picks=3, gold=120)
        self.assertTrue(mine.confirmed_cost(before, after))
        self.assertFalse(mine.confirmed_cost(before, replace(after, gold=121)))
        self.assertFalse(mine.confirmed_cost(before, replace(after, picks=2, gold=121)))

    def test_lit_pick_before_exit_at_all_multipliers(self):
        b = scan(sample("super_mine"))
        for rate in (2, 5, 10, 50):
            with self.subTest(rate=rate):
                b.multiplier = rate
                b.picks, b.gold, b.cave_depth = 0, rate, 2
                b.cells = {(-1, 5): "K", (-2, 3): "H", (0, 1): "k"}
                self.assertFalse(cave_exit(b)[0])
                self.assertEqual(plan(b), ("pick", (-1, 5)))
                b.cells[0, 0] = "P"
                self.assertEqual(plan(b), ("pick", (0, 0)))
                b.cells.pop((0, 0))
                b.gold -= 1
                self.assertTrue(cave_exit(b)[0])
                b.gold = rate
                b.cells.pop((-1, 5))
                self.assertTrue(cave_exit(b)[0])

    def test_super_mine_direct_purple_before_pick(self):
        b = scan(sample("super_mine"))
        b.alarm = True
        b.cells[0, 1] = "p"
        b.cells[-1, 3] = "K"
        b.treasure = (-1, 4, 2, 75)
        self.assertFalse(cave_exit(b)[0])
        self.assertEqual(plan(b), ("pick", (-1, 3)))
        b.cells[0, 1] = "P"
        b.cave_depth = 2
        self.assertFalse(cave_exit(b)[0])
        self.assertEqual(plan(b), ("pick", (0, 1)))
        b.cells[-1, 2] = "V"
        self.assertEqual(plan(b), ("pick", (-1, 2)))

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

    def test_orange_reward_ignores_grid_scale_drift(self):
        frame = cv.copyMakeBorder(sample("orange_x6"), 1266, 269, 0, 0, cv.BORDER_CONSTANT)
        self.assertEqual(mine.reward_prompt(frame), (600, 2176))
        half = cv.resize(frame, (600, 1304), interpolation=cv.INTER_AREA)
        self.assertEqual(mine.reward_prompt(half), (300, 1088))

    def test_reward_borderline_dismiss_requires_strong_sale(self):
        from unittest.mock import patch

        img = sample("yellow_diamond")
        for sale, found in [(0.9313, True), (0.84, False)]:
            with patch("mine.match", side_effect=[(0.8778, 308, 112), (sale, 240, 100)]):
                self.assertEqual(mine.reward_prompt(img) is not None, found)

    def test_reward_prompt_uses_blank_area_for_different_gems(self):
        for name in ("yellow_diamond", "treasure3"):
            img = sample(name)
            img[380:810] = 0  # 名称与宝石图案不参与确认。
            x, y = mine.reward_prompt(img)
            self.assertEqual(x, 300)
            self.assertTrue(1060 < y < 1110)
            for top, bottom in ((820, 930), (1105, 1160)):
                partial = img.copy()
                partial[top:bottom] = 0
                self.assertIsNone(mine.reward_prompt(partial))
        self.assertIsNone(mine.reward_prompt(sample("goHere")))
        self.assertIsNone(mine.reward_prompt(sample("exit_dialog")))

    def test_silver_requires_full_offer(self):
        img = sample("goHere")
        self.assertIsNotNone(cave_prompt(img))
        for top, bottom in [(440, 490), (800, 865), (870, 945)]:
            partial = img.copy()
            partial[top:bottom] = 0
            self.assertIsNone(cave_prompt(partial))

    def test_high_offer_checks_both_numbers_and_button(self):
        img = cv.copyMakeBorder(sample("super_offer"), 395, 330, 0, 0, cv.BORDER_CONSTANT)
        self.assertEqual(cave_prompt(img), (50, (406, 923)))
        partial = img.copy()
        partial[885:970] = 0
        self.assertIsNone(cave_prompt(partial))
        # 用同一张邀请里的 5 替换 0，模拟其他矿山的 ×55 邀请。
        img[450:495, 246:303] = img[450:495, 306:363].copy()
        img[840:870, 280:296] = img[840:870, 264:280].copy()
        self.assertIsNone(cave_prompt(img))
        img[840:870, 405:421] = img[840:870, 389:405].copy()
        self.assertEqual(cave_prompt(img), (55, (406, 923)))

    def test_diamond_offer_reads_wider_x10_badge(self):
        # 钻石矿山 ×10 实机弹窗：黄色奖励数字的「1」略宽，仍需读出两组一致的 10。
        img = cv.copyMakeBorder(
            sample("diamond_offer"), 395, 330, 0, 0, cv.BORDER_CONSTANT
        )
        self.assertEqual(cave_prompt(img), (10, (406, 923)))

    def test_silver_side_opening(self):
        self.assertEqual(plan(scan(sample("side10"))), ("pick", (0, 1)))
        self.assertEqual(plan(scan(sample("side7"))), ("pick", (-3, 5)))

    def test_rescue_before_white_opens_purple(self):
        b = scan(sample("now"))
        rows = ["C..YY.", "H..CyY", "...Xkc", "Y.Yy__", "..Yyyy", "C.Yyyc", "yWpyw_"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = set()
        self.assertEqual(plan(b), ("pick", (-4, 3)))
        b.cells[-4, 3] = "."
        b.cells[-4, 4] = "K"
        self.assertEqual(plan(b), ("pick", (-4, 4)))
        b.cells[-4, 4] = "."
        self.assertEqual(plan(b), ("pick", (0, 1)))

    def test_open_purple_through_white_instead_of_dirt(self):
        b = scan(sample("now"))
        rows = ["Y.Y.Y.", "C.Y...", "yY....", "Y...W.", "..WCcW", ".Cypw_", "Y_yc_y"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = {(-3, 4), (-1, 4)}
        # 第 6 列白石经暗空格点亮水泥白石，绕开紫晶左侧纯黄土。
        self.assertEqual(plan(b), ("pick", (-2, 5)))
        b.cells[-2, 5] = "."
        b.cells[-1, 4] = "W"
        self.assertEqual(plan(b), ("pick", (-1, 4)))
        b.cells[-1, 4] = "S"
        self.assertEqual(plan(b), ("pick", (-1, 4)))

    def test_purple_route_reuses_hard_white(self):
        b = scan(sample("now"))
        rows = ["yyyC..", "cYY..C", "Y.Y...", "Y....Y", "Y..YYc", "..Wyyy", "CY_ypw"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = {(-1, 2)}
        self.assertEqual(plan(b), ("pick", (-1, 2)))
        b.cells[-1, 2] = "S"
        self.assertEqual(plan(b), ("pick", (-1, 2)))

    def test_two_pick_route_lights_extra_pick(self):
        # 第 17 步：两镐敲水泥或连挖两块黄土都能点亮紫晶，后者还点亮左边的镐头。
        b = scan(sample("now"))
        rows = [".YY...", "...Y.Y", "C..Y.Y", "yCY...", "ykyY.Y", "ykpC.Y", "cyyyYw"]
        b.cells = {(r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)}
        b.hard = set()
        self.assertIn(plan(b), [("pick", (-3, 2)), ("pick", (-2, 3))])
        b.cells[-2, 1] = "y"
        self.assertEqual(plan(b), ("pick", (-1, 3)))
        b.cells[-2, 1] = "k"
        b.cells[-2, 2] = "?"
        self.assertEqual(plan(b), ("pick", (-1, 3)))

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
        b.hard = {(-2, 1), (-1, 1)}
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

    def test_dark_revealed_treasure_4x4(self):
        self.assertEqual(find_treasure(sample("rock4_progress"), 6), (-3, 1, 4, 14))
        self.assertEqual(find_treasure(sample("dark_reveal4_native"), 6), (-3, 1, 4, 0))
        region = sample("dark_reveal4")
        self.assertEqual(find_treasure(region, 6), (-3, 1, 4, 0))
        # 深色岩石本身不足以确认奖励，底部也要有紫色碎晶。
        region[486:530, 120:360] = 0
        self.assertIsNone(find_treasure(region, 6))

    def test_treasure_skips_covered_tiles_and_restores_them(self):
        from unittest.mock import patch

        img = sample("rock5")
        tracker = Tracker()
        with patch("mine.classify", wraps=classify) as classify_tile:
            board = tracker.scan(img)
            self.assertEqual(classify_tile.call_count, len(board.cells) - 4)
        self.assertEqual(board.cells[0, 4], "R")
        # 动画消失时，即使局部像素相同也不可复用上一帧的矿框标记。
        with patch("mine.find_treasure", return_value=None):
            uncovered = tracker._incremental(img)[0]
            self.assertNotIn("R", uncovered.cells.values())
            self.assertEqual(uncovered.cells, scan(img).cells)

    def test_white_under_debris_before_opening_soil(self):
        b = scan(sample("now"))
        rows = ["Y.....", "..YY.C", "YYyY..", "yyy_Y.", "_ycyY.", "yyywY.", "_c_wwY"]
        b.cells = {
            (r, c): v for r, row in enumerate(rows, -6) for c, v in enumerate(row)
        }
        b.hard = set()
        b.cells[0, 5] = classify(sample("white_debris"))
        self.assertEqual(plan(b), ("pick", (0, 5)))
        self.assertEqual(b.cells[0, 5], "W")

    def test_golden_reward_touching_line(self):
        tracker = Tracker()
        for name in ("golden_reveal", "gold_line"):
            img = sample(name)
            b = scan(img)
            self.assertEqual(b.treasure, (-1, 4, 2, 0), name)
            self.assertEqual(plan(b), ("pick", (0, 4)))
        video = sample("gold_line")
        tracker.scan(video)
        mine._line_roi(video, tracker.geom)
        # 两条有效深度线仍要拒绝。
        video[1350:1356, 144:1060] = (55, 215, 250)
        video[1722:1728, 144:1060] = (55, 215, 250)
        with self.assertRaisesRegex(ValueError, "唯一深度线"):
            scan(video)

    def test_orange_reward_in_wooden_frame(self):
        region = sample("orange_reward")
        self.assertEqual(find_treasure(region, 6), (-1, 2, 2, 0))
        # 外圈被亮色覆盖时不能将飞溅动画当作已露出的奖励。
        cv.rectangle(region, (160, 400), (319, 559), (255, 255, 255), 18)
        self.assertIsNone(find_treasure(region, 6))

    def test_revealed_treasure_3x3(self):
        b = scan(sample("revealed3"))
        self.assertTrue(b.alarm)
        self.assertEqual(b.treasure, (-2, 0, 3, 0))
        self.assertEqual(decision(b)[1:3], ("pick", (-1, 1)))
        self.assertEqual(decision(b)[3], "采集3×3宝石")
        self.assertIsNone(scan(sample("alert")).treasure)

    def test_treasure_warning_requires_fresh_frame(self):
        with self.assertRaisesRegex(ValueError, "附近有宝藏"):
            find_treasure(sample("treasure_warning"), 6)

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

    def test_cached_right_edge_recovers_dark_purple(self):
        # 第 9 步后矿工离开右下角，图案右半边重新露出。
        clear = sample("now")
        b = scan(clear)
        x, y = b.point((0, 5))
        clear[y - 33:y + 33, x - 40:x + 40] = sample("right_dark_purple")[7:73]
        covered = clear.copy()
        covered[y - 33:y + 33, x + 1:x + 40] = (19, 25, 41)
        tracker = Tracker()
        self.assertEqual(tracker.scan(covered).cells[0, 5], "y")
        self.assertEqual(scan(clear).cells[0, 5], "p")
        self.assertEqual(tracker.scan(clear).cells[0, 5], "p")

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
