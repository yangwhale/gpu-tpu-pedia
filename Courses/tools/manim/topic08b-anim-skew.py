# -*- coding: utf-8 -*-
r"""专题九 · 第十四节「省下的计算，常在下一个同步点被等回去一截」—— Topic08bSkew。
放在滑窗那一刀的静态图 fig-flash-eaten 下面；画面里不写课件节号。

⭐ 为什么非动不可（构建手册 10 · 第一节：增量只能来自时间或第三维）
  静态图画得出「省了 204、只兑现 168」这个结果，画不出过程：三颗设备进度不齐，
  一步的终点由最慢那颗定。压短不在关键路径上的那颗，它只是更早到、等得更久，终点一动不动；
  压短最慢那颗，终点往左挪，挪到下一颗最慢的就停住 —— 省下的后一截又变成它的等。
  「省下多少」和「终点挪多少」两个计数器一个涨、一个停，只有在时间里才看得见。

⛔ 数据从哪来
  · 画面里的长度、两个计数器全是示意单位（不按比例），不写毫秒。
  · 只有最后一行小字是实测：滑窗那一刀省下的注意力计算 204 毫秒、一步只少 168 毫秒
    （tools/topic08b_num_flash.py 的 SWA_SAVED，断言钉住）。

⛔ 刻意没画
  · 同步点之后的那一段（集合通信本身）；只画「各自算完 → 在同步点等齐」。
  · 进度不齐的原因（随机权重下的负载不均）：课件正文讲。

📌 渲染（在 Courses/ 下）：
   构建手册/脚本/render.sh tools/manim/topic08b-anim-skew.py Topic08bSkew WebPages/media/topic08b-skew.mp4
   每一幕落地的停点写进 steps/Topic08bSkew.json（课件挂 data-pauses）。

⭐ 写法：时钟式。唯一的 ValueTracker ＝ 片内时间；三颗设备的计算长度、字幕号都是 state(u) 的纯函数。
   复位只定义在 state 的倒放段（三条计算长回去），末帧按定义就是第 0 帧。
"""
import json
import os
import sys

import manim as _mn; _mn.Text.set_default(font="Noto Sans CJK SC"); _mn.MarkupText.set_default(font="Noto Sans CJK SC")   # 统一字体
from manim import (Scene, VGroup, Rectangle, Line, Text, ValueTracker, always_redraw,
                   WHITE, GREY, GREY_B, BLUE, RED, YELLOW, UP, DOWN, linear)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import topic08b_num_flash as NF  # noqa: E402

STEPS_DIR = os.path.join(HERE, "steps")

# ── 实测（只用在最后一行小字）──────────────────────────────────────
SAVED_MS, STEP_MS = NF.SWA_SAVED
assert (SAVED_MS, STEP_MS) == (204, 168)

# ── 示意单位：三颗设备各自的计算量（甲、乙、丙）─────────────────────
C0 = (60, 80, 70)        # 第 0 帧：乙最慢，终点由乙定
C1 = (40, 80, 70)        # 第一幕：只压甲 20
C2 = (40, 60, 70)        # 第二幕：再压乙 20 —— 终点只挪到丙
C3 = (40, 60, 60)        # 第三幕：再压丙 10 —— 终点跟着走
STAGES = [C0, C1, C2, C3]


def end_of(c):
    return max(c)


def saved(c):
    return sum(C0) - sum(c)


def shorter(c):
    return end_of(C0) - end_of(c)


# 每一幕的账（断言钉住叙事）：省下的 / 终点挪的
assert [(saved(c), shorter(c)) for c in STAGES] == [(0, 0), (20, 0), (40, 10), (50, 20)]
assert end_of(C1) == end_of(C0)                    # 压不在关键路径上的那颗：终点不动
assert end_of(C2) - end_of(C0) == -(C0[1] - C0[2])  # 压最慢那颗：只挪到下一颗最慢的
assert C2[1] < end_of(C2)                          # 乙压过头的那截又变成乙在等

# ── 几何 ──────────────────────────────────────────────────────────
X0 = -3.3                 # 一步开始
SC = 0.075                # 每示意单位多少画面宽
H = 0.62
LANE_Y = (1.1, 0.15, -0.8)
NAMES = ("设备甲", "设备乙", "设备丙")
NXT = 1.5                 # 同步点之后露出一截「下一步…」

# ── 时间表（秒）───────────────────────────────────────────────────
T_HOLD0 = 2.4             # 第 0 帧：①
T_MOVE = 2.2              # 每一幕的压缩动作
T_HOLD = (3.0, 3.4, 2.8)  # 每一幕落地后停多久
T_FIN = 3.8               # 结论 ＋ 实测
starts = []
_t = T_HOLD0
for k in range(3):
    starts.append(_t)
    _t += T_MOVE + T_HOLD[k]
T_RW0 = _t + T_FIN
T_RW = 1.4
T_TOTAL = T_RW0 + T_RW + 0.4
# 停点：每一幕压完、字幕换好后 0.5 秒；结论那句出来后 1.2 秒
PAUSES = [round(s + T_MOVE + 0.5, 2) for s in starts] + [round(_t + 1.2, 2)]


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, p):
    return tuple(x + (y - x) * p for x, y in zip(a, b))


def state(u):
    """片内时间 u → (三颗的计算长度, 字幕号)。⭐ 复位只定义在这里。"""
    if u >= T_RW0:                                  # 倒放：三条计算长回去，字幕回第一句
        return lerp(C3, C0, clamp((u - T_RW0) / T_RW)), 0
    if u < starts[0]:
        return C0, 0
    for k in range(3):
        s = starts[k]
        if u < s + T_MOVE:
            return lerp(STAGES[k], STAGES[k + 1], (u - s) / T_MOVE), k + 1
        if u < s + T_MOVE + T_HOLD[k]:
            return STAGES[k + 1], k + 1
    return C3, 4


assert state(0.0) == (C0, 0) and state(T_TOTAL) == (C0, 0)   # 末帧 ≡ 首帧，按定义成立

CAPS = [
    ["乙的活最多：甲、丙先到同步点，停着等乙", "一步的终点由最慢的乙决定"],
    ["只把甲压短 20：甲更早到，等得更久", "终点一动不动：省下的全落在等待里"],
    ["压最慢的乙 20：终点只挪到丙，挪了 10", "另一半被等了回去：现在乙在等丙"],
    ["再压丙 10：乙、丙一起到", "终点又挪了 10"],
    ["省下的计算，只有关键路径上的那截兑现"],
]
assert all(len(s) <= 22 for c in CAPS for s in c)
TITLE = "省下的计算，常在下一个同步点被等回去一截"
REAL = "实测（滑窗那一刀）：省下注意力计算 %d 毫秒，一步只少 %d 毫秒" % (SAVED_MS, STEP_MS)
NOTE = "示意，不按比例；计数器是示意单位"


def tx(s, size=24, color=WHITE, bold=False):
    return Text(s, font_size=size, color=color, weight="BOLD" if bold else "NORMAL")


def bar(x0, x1, y, color, fill=0.8):
    w = max(x1 - x0, 1e-3)
    return Rectangle(width=w, height=H, stroke_width=0, fill_color=color,
                     fill_opacity=fill if x1 - x0 > 1e-3 else 0).move_to([(x0 + x1) / 2, y, 0])


def xu(v):
    return X0 + v * SC


class Topic08bSkew(Scene):
    def construct(self):
        tr = ValueTracker(0.0)

        def st():
            return state(tr.get_value())

        self.add(tx(TITLE, 32, WHITE, True).to_edge(UP, buff=0.25))

        # 车道标签、起点线、「原来终点」刻度（固定）
        top, bot = LANE_Y[0] + H / 2 + 0.1, LANE_Y[-1] - H / 2 - 0.1
        for y, name in zip(LANE_Y, NAMES):
            self.add(tx(name, 26, BLUE, True).move_to([X0 - 1.1, y, 0]))
        self.add(Line([X0, top, 0], [X0, bot, 0], color=GREY, stroke_width=3))
        e0 = xu(end_of(C0))
        self.add(Line([e0, bot - 0.02, 0], [e0, bot - 0.3, 0], color=GREY, stroke_width=3))
        self.add(tx("原来终点", 24, GREY).move_to([e0, bot - 0.52, 0]))

        # 条内文字：建一次，按长度挪位置、切透明度
        lab_run = [tx("在算", 24, WHITE, True) for _ in NAMES]
        lab_wait = [tx("等", 24, WHITE, True) for _ in NAMES]
        lab_sync = tx("同步点（一步的终点）", 24, YELLOW, True)
        lab_next = tx("下一步…", 24, GREY_B)

        def upd_labels(_m=None):
            c, _ = st()
            e = xu(end_of(c))
            for i, y in enumerate(LANE_Y):
                lab_run[i].move_to([(X0 + xu(c[i])) / 2, y, 0])
                w = e - xu(c[i])
                lab_wait[i].move_to([(xu(c[i]) + e) / 2, y, 0]).set_opacity(clamp((w - 0.45) / 0.25))
            lab_sync.move_to([e, top + 0.3, 0])
            lab_next.move_to([e + NXT / 2 + 0.1, LANE_Y[1], 0])

        labels = VGroup(*lab_run, *lab_wait, lab_sync, lab_next)

        def lanes():
            c, _ = st()
            e = xu(end_of(c))
            g = VGroup()
            for i, y in enumerate(LANE_Y):
                g.add(bar(X0, xu(c[i]), y, BLUE))
                g.add(bar(xu(c[i]), e, y, RED, 0.7))
                if end_of(c) - c[i] < 0.3:             # 关键路径：最慢那颗描黄边
                    g.add(Rectangle(width=xu(c[i]) - X0, height=H, stroke_color=YELLOW, stroke_width=4, fill_opacity=0)
                          .move_to([(X0 + xu(c[i])) / 2, y, 0]))
            g.add(Line([e, top, 0], [e, bot, 0], color=YELLOW, stroke_width=5))
            g.add(Rectangle(width=NXT, height=top - bot - 0.2, stroke_color=GREY, stroke_width=2, fill_opacity=0)
                  .move_to([e + NXT / 2 + 0.1, LANE_Y[1], 0]))
            return g

        lanes_mob = always_redraw(lanes)
        self.add(lanes_mob)
        upd_labels()                                   # ⛔ 先手动算一次
        labels.add_updater(upd_labels)
        self.add(labels)

        # 计数器：标签固定，条和数字每帧现画（数字 Text 缓存）
        CY = [-2.18, -2.78]
        CX0 = -2.4
        self.add(tx("省下的计算", 24, BLUE, True).move_to([CX0 - 1.35, CY[0], 0]))
        self.add(tx("终点往左挪", 24, YELLOW, True).move_to([CX0 - 1.35, CY[1], 0]))
        self.add(tx(NOTE, 24, GREY).move_to([3.6, CY[1], 0]))
        self.add(tx("黄框 ＝ 最慢那颗（关键路径）", 24, GREY).move_to([3.6, CY[0], 0]))
        cache = {}

        def num(v, color):
            k = (v, color)
            if k not in cache:
                cache[k] = tx(str(v), 26, color, True)
            return cache[k].copy()

        CSC = 0.05

        def counters():
            c, _ = st()
            g = VGroup()
            for y, v, col in ((CY[0], sum(C0) - sum(c), BLUE), (CY[1], end_of(C0) - end_of(c), YELLOW)):
                w = max(v * CSC, 1e-3)
                g.add(Rectangle(width=w, height=0.38, stroke_width=0, fill_color=col,
                                fill_opacity=0.8 if v > 1e-6 else 0).move_to([CX0 + w / 2, y, 0]))
                g.add(num(round(v), col).move_to([CX0 + w + 0.4, y, 0]))
            return g

        counters_mob = always_redraw(counters)
        self.add(counters_mob)

        # 字幕：建一次，按区间切透明度；实测小字跟结论同一区间
        caps = []
        for k, lines in enumerate(CAPS):
            col = YELLOW if k in (2, 4) else GREY_B
            g = VGroup(*[tx(s, 26, col, k == 4) for s in lines]).arrange(DOWN, buff=0.1)
            g.move_to([0, 2.6, 0])
            caps.append(g)
        real = tx(REAL, 24, WHITE).move_to([0, -3.42, 0])

        def show_cap(m, k):
            m.set_opacity(1.0 if st()[1] == k else 0.0)
        for k, m in enumerate(caps):
            show_cap(m, k)                              # ⛔ 先手动算一次
            m.add_updater(lambda m, k=k: show_cap(m, k))
            self.add(m)
        show_cap(real, 4)
        real.add_updater(lambda m: show_cap(m, 4))
        self.add(real)

        self.play(tr.animate.set_value(T_TOTAL), run_time=T_TOTAL, rate_func=linear)
        self.play(tr.animate.set_value(T_TOTAL), run_time=1 / 30, rate_func=linear)   # 强制刷一帧（末帧 ＝ 第 0 帧）
        os.makedirs(STEPS_DIR, exist_ok=True)
        with open(os.path.join(STEPS_DIR, "Topic08bSkew.json"), "w") as fh:
            json.dump({"pauses": PAUSES, "duration": round(self.renderer.time, 2)}, fh)
