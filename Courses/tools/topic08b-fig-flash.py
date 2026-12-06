# -*- coding: utf-8 -*-
r"""专题九 · 第十四节「换一个模型：一夜七刀」的七张图（公开的 Hy4 flash，64 片 v7x，2026-12-06 补）。

fig8b-flash-curve    回答：从第一次上卡到一夜结束，一步怎么一站一站变短？—— 9.31 → 3.243 秒（有效 6.94% → 19.93%），
                     一夜七刀 4.760 → 3.243；对主线 Hy4 每 TFLOP 慢 1.96 倍 → 1.34 倍；25% 线 2.585 秒。
fig8b-flash-keys     回答：配置里值一样的键，为什么在 flash 上没生效？—— 优化器重排写的那串批轴要从参数专家维的切法开头（参数切法是新写法的前缀），
                     主线对上、flash 对不上，分区器补 40 条点对点搬运；改写法后剩 4 条。
fig8b-flash-dma      回答：排序两个核慢在哪？—— 卡在一行一条地发搬运（每行一大半指令包是越界检查、挤一条队列），不在带宽；
                     收益一半是核自己，一半是同时在跑的集合通信变快（推断机理）。
fig8b-flash-3d       回答：3D 布局为什么编不过、零拷贝怎么修？—— 每 token 12 行不是 8 的倍数；块按 16 行声明、多出 4 行落在数组外。
fig8b-flash-rows     回答：派发字节一样，flash 为什么还慢？—— 行多 4 倍；激活缓冲 3 倍；按行的固定开销随行数涨。
fig8b-flash-eaten    回答：省下的计算为什么没全变成步时？—— 下一个同步点把一截等了回去；边界交换字节少 57 倍、等待不降反升。
fig8b-flash-bitwise  回答：数对不上时先问什么？—— 三个问题，三个例子。
fig8b-flash-balance  回答：账上的「等通信」是通信慢，还是在等最慢的分片？—— 人造完全均衡路由（诊断）同一步 3231.6 → 2785.1 毫秒，
                     少的 447 里 422 是等待，三个同步点各少约 110；专家权重收集的等待 247 → 217 基本没动。
                     刻意没画：真实权重下的推断（2.90–3.09 秒，进正文折叠）；「其余」不拆分项（只画它的算与等合计）。

⛔ 数字全部 import 自 topic08b_num_flash.py（不改它）；派生数在本文件现算并断言。只有一个数不在那边：
   换配方、换窗口那一站 5.412 秒（衔接，不是优化），出处同一份事实底稿 A 表。
⛔ 公开课：不写客户、人名、内部仓库/分支/作业/主机/集群/桶名、开关配置键名；不写本课节号。
刻意没画：两颗小核分工、梯度车道键那两处「值一样没生效」（照搬反而变慢，正文讲）；每个开关的数值类别细节（进 src）。
"""
import topic08_figfont  # noqa: F401
from topic03_draw import Fig, BL, OR, GR, RD, GY, INK, GY2, LINE, LINE2, PU, CY, BR
Fig.BAND_KEEP_LINES = 0
import topic08b_num_flash as N

W = 1400
LBL = "#a8c7fa"          # 浅蓝（同课 dsa3 图的「起点」色）
LRD = "#f6aea9"
LGR = "#a8dab5"
LOR = "#fdd09a"
LGY = "#dadce0"
NIGHT_BG = "#fef7e0"

RECIPE_SWITCH = 5.412     # 换配方（补舍入对齐开关）＋ 改 19 步窗口：衔接，不是优化（事实底稿 A 表「衔接」行）


def pct(a, b):
    return (a - b) / a * 100


# ═══════════════════════════════════════════════════════════════════════
# ① 全程
# ═══════════════════════════════════════════════════════════════════════
def fig_curve():
    night_pct = pct(N.B5, N.B14)
    assert abs(night_pct - 31.9) < 0.05, night_pct
    assert (N.PERTF_B5, N.PERTF_B14) == (1.96, 1.34) and N.LINE25 == 2.585
    m3d = N.mfu(N.V2_RESULT[1])
    assert abs(m3d - 17.03) < 0.01, m3d          # 746.46 ÷ 3.796 ÷ 1155
    rows = [
        # (左标签, 秒, 颜色, 右标签, 粗体)
        ("起点（一步 8 个微批，折成每微批）", N.START_GA8, GY2, "%.2f 秒 · 有效 %.2f%%" % (N.START_GA8, N.mfu(N.START_GA8)), True),
        ("QK-Clip 统计挪进注意力核", N.QKCLIP, GY2, "%.3f 秒 · %.2f%% · 对一步一微批的 %.3f 同作业 −%.0f%%" % (N.QKCLIP, N.mfu(N.QKCLIP), N.START, pct(N.START, N.QKCLIP)), False),
        ("缓冲 4 倍 ＋ 整步回放", N.BUF4, OR, "%.3f 秒 · 变慢，为了一个 token 都不丢" % N.BUF4, False),
        ("重排切法、照搬主线专家路径", N.PORT, GY2, "%.3f 秒 · %.2f%%" % (N.PORT, N.mfu(N.PORT)), False),
        None,                                     # 衔接带
        ("三处小修合成（一夜开始）", N.B5, BL, "%.3f 秒 · %.2f%% · 每 TFLOP 是主线的 %.2f 倍" % (N.B5, N.mfu(N.B5), N.PERTF_B5), True),
        ("① 搬运核改发搬运的方式", N.B7, BL, "%.3f 秒 · %.2f%%" % (N.B7, N.mfu(N.B7)), False),
        ("② 优化器重排：专家在前", N.B8, BL, "%.3f 秒 · %.2f%%" % (N.B8, N.mfu(N.B8)), False),
        ("③ 单项对照：只开 3D 分组矩阵乘", N.V2_RESULT[1], "hollow", "%.3f 秒 · 对同代码 %.3f，不是基线" % (N.V2_RESULT[1], N.V2_RESULT[0]), False),
        ("④ ＋存下合并规约输出（③＋④ 合成）", N.B10, BL, "%.3f 秒 · %.2f%%" % (N.B10, N.mfu(N.B10)), False),
        ("⑤ 滑窗带状核 ＋ 边界只发 KV 潜变量", N.B11, BL, "%.3f 秒 · %.2f%%" % (N.B11, N.mfu(N.B11)), False),
        ("⑥ 路由排序换打包键", N.B13, BL, "%.3f 秒 · %.2f%%" % (N.B13, N.mfu(N.B13)), False),
        ("⑦ 激活只算有效行（一夜结束）", N.B14, BL, "%.3f 秒 · %.2f%% · 每 TFLOP 是主线的 %.2f 倍" % (N.B14, N.mfu(N.B14), N.PERTF_B14), True),
    ]
    f = Fig(W, "一行一站，条长是每个微批的步时（秒），从 0 起画：起点 9.31 秒（有效 6.94%%）；QK-Clip 统计挪进注意力核 6.190 秒（对一步一个微批的 9.668 秒同作业少 36%%，不是对 9.31）；"
               "缓冲 4 倍加整步回放 7.019 秒，变慢，为了一个 token 都不丢；重排切法、照搬主线专家路径 5.234 秒；"
               "中间一条灰带：换配方、换窗口，前后不可比；然后浅黄底框出的一夜：三处小修合成 4.760 秒（13.58%%），"
               "七刀之后到 3.243 秒（19.93%%），一夜少 %.1f%%。对主线 Hy4 每 TFLOP 从慢 1.96 倍到 1.34 倍；竖虚线是有效 25%% 对应的 2.585 秒。" % night_pct)
    y0 = f.header("一夜七刀：4.760 → 3.243 秒，有效 MFU 13.6% → 19.9%",
                  "一行一站，条长 ＝ 每个微批的步时（秒，从 0 起画）；右边是有效 MFU；浅黄底是一夜；空心细条是单项对照、不是台阶；竖虚线是有效 25% 的位置",
                  [(GY2, "一夜之前"), (OR, "变慢（换来不丢 token）"), (BL, "一夜：每刀之后的基线"), (GR, "25% 线")])
    RH, X0, SC = 40, 430, 62.0
    PH = 74 + RH * len(rows)
    py = f.panel(0, y0, W, PH, "64 片 v7x，每设备每微批 8192 token，随机权重起跑、只看相对", BL)
    yy0 = py + 22
    i_b5 = 5
    # 一夜底色
    ny0 = yy0 + i_b5 * RH - 6
    ny1 = yy0 + len(rows) * RH - 4
    f.box(14, ny0, W - 28, ny1 - ny0, NIGHT_BG, NIGHT_BG, 8)
    f.t(W - 30, ny0 + 24, "一夜：−%.1f%%" % night_pct, "#b06000", True, 16, "end")
    for i, r in enumerate(rows):
        yy = yy0 + i * RH
        if r is None:
            f.box(14, yy + 9, W - 28, 22, "#f1f3f4", "#f1f3f4", 4)
            f.t(X0 + N.LINE25 * SC + 20, yy + 24, "换配方、换取步窗口（%.3f 秒）：不是优化，前后不可比" % RECIPE_SWITCH, GY, False, 13.5)
            continue
        lab, v, col, rt, bold = r
        f.t(X0 - 14, yy + 22, lab, INK, bold, 14.5, "end")
        if col == "hollow":           # 单项对照：空心细条，不跟基线台阶混
            f.box(X0, yy + 10, v * SC, 12, "none", BL, 3, sw=1.6)
        else:
            f.box(X0, yy + 4, v * SC, 24, col, col, 3)
        f.t(X0 + v * SC + 10, yy + 22, rt, BL if (bold and col == BL) else (INK if bold else GY), bold, 14)
    x25 = X0 + N.LINE25 * SC
    f.line(x25, py + 10, x25, py + PH - 50, GR, 2.2, dash="6,4", arrow=False)
    f.t(x25 + 8, py + PH - 36, "25%% ＝ %.3f 秒" % N.LINE25, GR, True, 13.5)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "一夜多数刀跟基线复本同批比；步时还要再少 %.2f 秒（约 %d%%）才到 25%% 线" % (N.B14 - N.LINE25, N.GAP25), [])
    yb = f.src(yb + 10,
               "口径：64 片 v7x（128 个设备）、32K 图文第二阶段、每设备每微批 8192 token、真实长图文数据。全部从随机权重起跑（路由负载最不均，读数偏悲观），只看相对，不当绝对性能。"
               "起点是一步 8 个微批（74.50 秒 ÷ 8 ＝ 9.31 秒），之后每步一个微批；起点到「照搬主线专家路径」三站是旧配方、第 1–5 步中位；换配方、换窗口（5.412 秒）之后统一成 19 步取第 6–15 步中位，同一批放基线复本当噪声尺子。"
               "所以 9.31 ÷ 3.243 ≈ 2.87 倍只作直观参考，两端口径不同。",
               "有效 MFU ＝ 746.46 TFLOP（每设备每微批，按公开发布版的张量形状逐层数矩阵乘：训练按前向 × 3，扣跨文档注意力和填充，没有 MTP 不补，视觉塔按实际图像块数）÷ 步时 ÷ 1155 TFLOP/s。"
               "25% 线 ＝ 746.46 ÷ 0.25 ÷ 1155 ＝ 2.585 秒（本课推导，是按同族主线水平定的参照线，不是对外目标）。",
               "每 TFLOP 倍数（本课推导）＝（flash 步时 ÷ 746.46）÷（主线 3.8115 ÷ 1172.6），也就是两边有效 MFU 之比；主线是同一集群复跑的 Hy4 调好的配置（半层测试底座，每设备每步 4096 token）。两边 token 数、层数、结构都不同，这些差别都含在倍数里，只当量级。",
               "七刀各自的对照（多数同批，存下合并输出、只开 3D 两刀跨批）：两颗搬运核 4.756 → 4.244（−10.8%%，逐位）；优化器专家在前 4.244 → 4.020（−5.3%%）；只开 3D 分组矩阵乘 4.027 → 3.796（−5.7%%，逐位，这一行不是基线，所以不标有效 MFU）；"
               "存下合并规约的输出 4.030 → 3.905（−3.1%%）；滑窗带状核＋边界只发 KV 潜变量 3.702 → 3.548（−4.2%%）；路由排序换打包键 3.700 → 3.634（−1.8%%，逐位）；激活只算有效行 3.479 → 3.243（−6.8%%）。"
               "七刀＝图上浅黄底那段的七行，滑窗带状核与边界只发 KV 潜变量算一刀（中间另有一次固定小参数梯度求和次序，步时不变，没画）。" % ())
    f.save("fig8b-flash-curve.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ② 值一样，没生效
# ═══════════════════════════════════════════════════════════════════════
def fig_keys():
    o_f, w_f, o_m, w_m = N.OPT_WAIT
    assert (N.PERMUTE_BEFORE, N.PERMUTE_AFTER) == (40, 4)
    cut = pct(*N.CUTS[1][1:])
    assert abs(cut - 5.3) < 0.05, cut
    f = Fig(W, "三列：主线、flash 照搬原写法、flash 改写法。上排是参数的专家那一维沿哪根网格轴切，下排是优化器重排写的那串批轴；判据是下排要从上排那根轴开头。"
               "主线专家维沿上下文轴切，重排写上下文、专家，开头对上，一组 all-to-all 就完；flash 专家维沿独立的专家轴切，照搬同一串轴，开头是上下文，对不上，"
               "设备顺序要换而 all-to-all 换不了顺序，分区器补了 40 条点对点搬运；改写成专家、FSDP 后开头对上，只剩 4 条。底下：优化器段 flash 0.28 秒里 0.18 秒在等通信，主线 0.27 秒里只等 0.05 秒。")
    y0 = f.header("值一样，没生效：重排那串轴，要从参数专家维的切法开头",
                  "上排：参数的专家那一维沿哪根轴切；下排：重排写的那串批轴，要从上排那根轴开头；每根橙色短线是分区器补的一条点对点搬运",
                  [(GR, "开头对上"), (RD, "开头对不上"), (OR, "补的点对点搬运"), (GY2, "优化器在算"), (LRD, "优化器在等通信")])
    PH = 366
    py = f.panel(0, y0, W, PH, "三列各自一份最终程序", BL)
    cw = W / 3.0
    cols = (
        ("主线 Hy4", "上下文", ("上下文", "专家"), True, 0, "1 组 all-to-all"),
        ("flash 照搬", "专家", ("上下文", "专家"), False, N.PERMUTE_BEFORE, "all-to-all ＋ %d 条点对点" % N.PERMUTE_BEFORE),
        ("flash 改写法", "专家", ("专家", "FSDP"), True, N.PERMUTE_AFTER, "1 组 all-to-all ＋ %d 条" % N.PERMUTE_AFTER),
    )
    CW, CH = 96, 40
    for k, (ttl, pax, bat, ok, nperm, res) in enumerate(cols):
        x0 = k * cw + 24
        f.t(x0, py + 34, ttl, INK, True, 15)
        f.t(x0, py + 72, "专家维切在", GY, False, 13.5)
        f.t(x0, py + 140, "重排写的", GY, False, 13.5)
        gx = x0 + 96
        # 上排：参数专家维沿哪根轴切（一格）＋ 其余维示意
        col_u, tint_u = (GR, "#e6f4ea") if ok else (INK, "#fff")
        f.box(gx, py + 46, CW, CH, tint_u, GR if ok else GY2, 6, sw=1.6)
        f.t(gx + CW / 2.0, py + 72, pax, col_u, True, 15, "middle")
        f.box(gx + CW + 6, py + 46, 96, CH, "none", LINE, 6, dash="4,3")
        f.t(gx + CW + 54, py + 71, "…其余维", GY2, False, 13.5, "middle")
        # 下排：重排写的批轴；第一格要等于上排那根轴
        for j, a in enumerate(bat):
            xx = gx + j * (CW + 6)
            if j == 0:
                col, tint = (GR, "#e6f4ea") if ok else (RD, "#fce8e6")
                f.box(xx, py + 114, CW, CH, tint, col, 6, sw=1.6)
                f.t(xx + CW / 2.0, py + 140, a, col, True, 15, "middle")
            else:
                f.box(xx, py + 114, CW, CH, "#fff", GY2, 6)
                f.t(xx + CW / 2.0, py + 140, a, INK, True, 15, "middle")
        # 上下对齐的连线：要从这根轴开头
        f.line(gx + CW / 2.0, py + 88, gx + CW / 2.0, py + 112, GR if ok else RD, 2, dash=None if ok else "4,3")
        if ok:
            f.t(gx + 2 * CW + 18, py + 140, "✓ 开头对上", GR, True, 14)
        else:
            f.t(gx + 2 * CW + 18, py + 140, "✕ 开头对不上", RD, True, 14)
            f.t(x0, py + 190, "开头对不上 → 要换设备顺序", RD, False, 13.5)
            f.t(gx + CW / 2.0 + 8, py + 106, "✕", RD, True, 15)
        # 结果：点对点搬运短线
        f.t(x0, py + 244, res, OR if nperm >= 10 else (GR if nperm == 0 else INK), True, 15)
        for q in range(nperm):
            r_, c_ = divmod(q, 20)
            xx = x0 + c_ * 18
            yy = py + 262 + r_ * 26
            f.line(xx, yy + 16, xx + 10, yy, OR, 2.2, arrow=False)
        if nperm == 0:
            f.t(x0, py + 278, "不用补搬运", GY, False, 13.5)
        if nperm >= 10:
            f.t(x0, py + 330, "每条相当于 GPU 上一组成对的 send／recv", GY, False, 13.5)
    f._pan = None
    # 优化器段
    PH2 = 150
    y2 = y0 + PH + 18
    py2 = f.panel(0, y2, W, PH2, "优化器那一段：在算 ＋ 在等通信（秒，profile）", OR)
    X0, SC = 300, 1800.0
    for i, (lab, tot, wt) in enumerate((("flash 照搬", o_f, w_f), ("主线 Hy4", o_m, w_m))):
        yy = py2 + 22 + i * 50
        f.t(X0 - 14, yy + 22, lab, INK, True, 15, "end")
        f.box(X0, yy + 4, (tot - wt) * SC, 28, GY2, GY2, 3)
        f.box(X0 + (tot - wt) * SC, yy + 4, wt * SC, 28, LRD, LRD, 3)
        f.t(X0 + tot * SC + 12, yy + 23, "%.2f 秒，其中等 %.2f" % (tot, wt), RD if i == 0 else GY, i == 0, 14)
    f.t(X0 + 0.30 * SC + 200, py2 + 46, "改写法后一步 %.3f → %.3f 秒（−%.1f%%）" % (N.CUTS[1][1], N.CUTS[1][2], cut), BL, True, 15)
    f._pan = None
    yb = f.band(y2 + PH2 + 20, "ok", "同一个键值，参数专家维换了切法，效果就变：对标要看最终程序，不看配置", [])
    yb = f.src(yb + 10,
               "实测（最终编译产物 ＋ profile）：两边解析后的完整配置逐键比 1430 个键，1195 个值一样；值一样但效果不同的有 4 个，其中用最终程序证实「没生效」的是 3 处，这张图画的是第一处。"
               "判据出自公开 MaxText 优化器代码里这段重排的说明：让参数在专家那一维上原有的切法，保持为新写的那串轴的开头（前缀）。主线专家维沿上下文轴切，写的 [上下文, 专家] 从上下文开头；flash 专家维沿独立的专家轴切，照搬同一串轴就从上下文开头，对不上，设备顺序要换、all-to-all 换不了顺序，分区器补点对点搬运（最终程序里 40 条核上的点对点）；改成 [专家, FSDP] 后变成一组 all-to-all，点对点剩 4 条。",
               "优化器段读数取自改之前那一版的 profile：flash 0.28 秒里等通信 0.18 秒，主线 0.27 秒里等 0.05 秒。改写法在两个不同底座上都是 −5.3%；数值类别是改求和顺序（舍入点没有增删，短跑偏差和噪声尺子同分布）。",
               "示意：上排只画参数专家那一维沿哪根轴切，「…其余维」是别的维度的切法，没画；下排第二格（专家、FSDP）不参与开头判据，画成中性色。")
    f.save("fig8b-flash-keys.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ③ 卡在发搬运，不在带宽
# ═══════════════════════════════════════════════════════════════════════
def fig_dma():
    b_all, b_chk, b_aft = N.DMA_BUNDLE
    ms = N.DMA_ROWS * N.DMA_NS_ROW * 1e-6
    assert N.DMA_ROWS == 131072 and abs(ms - 1.28) < 0.01
    g, k_self, k_coll = N.DMA_GAIN
    cut = pct(N.B7_BASE, N.B7)
    assert abs(cut - 10.8) < 0.05
    f = Fig(W, "上半：一行一条搬运的指令流示意，格长等于指令包数。改前每行 16.4 个指令包，其中约 13 个是两道串行越界检查，所有行挤一条队列；"
               "改后每行约 4.1 个包，两条队列交替。例子：一次调用 65,536 个 token 乘每个挑 16 位专家除以 8 个分片，等于 131,072 行，每行约 9.8 纳秒，约 1.3 毫秒；按带宽读写各一遍只该约 0.2 毫秒。"
               "下半：profile 两格差 0.54 秒，等于两个核自己 0.28 秒，加小核上三类集合通信每次快 11 到 16% 省下的 0.26 秒（这一半的机理是推断）。同作业基线 4.756 到 4.244 秒，少 10.8%，逐位。")
    y0 = f.header("卡在发搬运，不在带宽：一行一条，每条大半时间在做越界检查",
                  "上：同样 8 行搬运的指令流，格长 ＝ 指令包数（示意）；下：profile 两格差少的 0.54 秒拆成两块（秒）",
                  [(LGY, "越界检查"), (BL, "真正发搬运"), (CY, "第二条队列"), (GR, "两个核自己省的"), (LGR, "集合通信变快省的（推断机理）")])
    PH = 304
    py = f.panel(0, y0, W, PH, "排好序以后把 token 搬进专家缓冲：一行一条搬运", BL)
    X0, U = 150, 8.6                     # 每个指令包 8.6 px
    NR = 8
    # 改前
    yy = py + 46
    f.t(X0 - 14, yy + 20, "改前", INK, True, 15, "end")
    x = X0
    for r in range(NR):
        f.box(x, yy + 4, b_chk * U, 24, LGY, LGY, 2)
        f.box(x + b_chk * U, yy + 4, (b_all - b_chk) * U, 24, BL, BL, 2)
        x += b_all * U + 2
    f.t(X0, yy + 50, "每行 %.1f 个指令包，约 %d 个是两道串行越界检查；8 行全挤一条队列" % (b_all, b_chk), GY, False, 14)
    # 改后
    yy2 = py + 124
    f.t(X0 - 14, yy2 + 20, "改后", INK, True, 15, "end")
    x = X0
    for r in range(NR):
        col = BL if r % 2 == 0 else CY
        f.box(x, yy2 + 4, b_aft * U, 24, col, col, 2)
        x += b_aft * U + 2
    f.t(x + 12, yy2 + 22, "每行约 %.1f 个包，两条队列交替" % b_aft, BL, True, 14)
    # 锚点例子
    ya = py + 196
    f.box(24, ya, W - 48, 70, "none", LINE, 8)
    f.t(44, ya + 30, "一次调用：%s 个 token × 每个挑 %d 位专家 ÷ %d 个分片 ＝ %s 行（128K 行）× 每行约 %.1f 纳秒 ≈ %.1f 毫秒"
        % (format(N.DMA_TOK, ","), N.DMA_TOPK, N.DMA_EP, format(N.DMA_ROWS, ","), N.DMA_NS_ROW, ms), INK, True, 15)
    f.t(44, ya + 56, "按带宽只该约 0.2 毫秒：每行耗时跟行宽无关，顺序取和乱序取一样快 —— 时间花在「发」上", GY, False, 14)
    f._pan = None
    PH2 = 196
    y2 = y0 + PH + 18
    py2 = f.panel(0, y2, W, PH2, "省下的 0.54 秒从哪来（profile 两格差）", GR)
    X1, S1 = 150, 1300.0
    yy = py2 + 30
    f.box(X1, yy, k_self * S1, 34, GR, GR, 3)
    f.box(X1 + k_self * S1, yy, k_coll * S1, 34, LGR, LGR, 3)
    f.t(X1 + k_self * S1 / 2.0, yy + 23, "两个核自己 %.2f" % k_self, "#fff", True, 15, "middle")
    f.t(X1 + (k_self + k_coll / 2.0) * S1, yy + 23, "集合通信变快 %.2f" % k_coll, "#0d652d", True, 15, "middle")
    f.t(X1 + g * S1 + 12, yy + 23, "＝ %.2f 秒" % g, INK, True, 15)
    f.t(X1 - 14, yy + 23, "合计", INK, True, 15, "end")
    # 三类集合通信每次快多少
    cc = (("reduce-scatter", 14), ("all-gather", 11), ("all-to-all", 16))
    for i, (nm, p) in enumerate(cc):
        xx = X1 + i * 250
        f.t(xx, py2 + 100, nm, INK, True, 14)
        f.box(xx, py2 + 110, (100 - p) * 1.6, 14, LGY, LGY, 2)          # 改后还剩的
        f.box(xx + (100 - p) * 1.6, py2 + 110, p * 1.6, 14, LGR, LGR, 2)  # 省下的那截
        f.t(xx + 168, py2 + 122, "−%d%%" % p, "#0d652d", True, 14)
    f.t(X1 - 14, py2 + 122, "每次耗时", GY, False, 13.5, "end")
    f.t(X1 + 780, py2 + 158, "三根细条：整条 ＝ 改前，浅绿 ＝ 省下的那截", GY, False, 13.5)
    f.t(X1, py2 + 158, "小核上这三类每次都快了：推断是旧核几千万条小搬运拖慢了同时在跑的集合通信", GY, False, 14)
    f.t(X1 + 780, py2 + 106, "同作业基线 %.3f → %.3f 秒" % (N.B7_BASE, N.B7), BL, True, 16)
    f.t(X1 + 780, py2 + 130, "−%.1f%%，逐位" % cut, BL, True, 16)
    f._pan = None
    yb = f.band(y2 + PH2 + 20, "ok", "慢的不是搬多少字节，是一条条地发：去掉越界检查、两条队列交替，搬运本身和加法顺序都不变", [])
    yb = f.src(yb + 10,
               "实测：两个核（把 token 排进专家缓冲、把专家输出加回 token）改前每次 1.375 ／ 2.188 毫秒，改后 0.598 ／ 0.693 毫秒，每步各 123 次，合计少约 0.28 秒；"
               "每行 16.4 个指令包里约 13 个是越界检查（读编译出的指令包），去掉后约 4.1 个；每行耗时和行宽无关（1 × 128 与 12 × 128 每行 5.30 ／ 5.43 纳秒），顺序索引和随机索引一样快。"
               "改法：关越界检查（用 14 个边界用例和逐个读代码钉住索引上下界作前提）、两条队列交替、输出单独一块缓冲、发搬运与累加拆两个循环。",
               "锚点例子是本课推导：一次调用的行数按平均负载算（4 倍缓冲里平均四分之一是有效行）。每行 9.8 纳秒有两个独立来源：按编出来的指令包推算，和微基准实测（1 倍负载 130,774 行用 1.278 毫秒）。按带宽只该约 0.2 毫秒是按每设备约 3.5 TB/s 推断的：131,072 行 × 3 KB ≈ 0.40 GB，读写各一遍约 0.23 毫秒，加回那颗约 0.17 毫秒（本课推导）。"
               "上半那 8 行是示意：格长按指令包数画，两条队列交替只画成颜色交替，不表示两条队列在时间上并行多少。",
               "另一半 0.26 秒：同一对 profile 里，小核上 reduce-scatter 每次快 14%、all-gather 快 11%、all-to-all 快 16%（all-reduce 只快 3%，所以说三类）。"
               "「旧核海量小搬运拖慢了同时进行的集合通信」是推断，抢搬运引擎还是抢显存带宽没有细分。上卡同批 4.756 → 4.244 秒，19 步 loss 与梯度范数逐位；4.756 是同一批里的基线复本，一夜曲线上这一刀的起点 4.760 是七刀之前的合成基线，口径不同、百分比都是 10.8%。")
    f.save("fig8b-flash-dma.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ④ 每个 token 12 行
# ═══════════════════════════════════════════════════════════════════════
def fig_3d():
    D0 = N.D0
    assert D0 == 12 and D0 % 8 and all(v % 8 == 0 for v in (16, 24, 40, 56))
    a, b = N.V1_COPY_MS
    assert b - a == 89
    cut = pct(*N.V2_RESULT)
    assert abs(cut - 5.7) < 0.05
    f = Fig(W, "一个 token 的专家潜变量 1536 维按 12 行乘 128 存。实测编译器的布局折叠只在每 token 行数是 8 的倍数时允许，12 不行。"
               "左：12 行的块停在两条 8 行格线中间，不是 8 的倍数。中：第一版先拷进补到 16 行的暂存再折叠，能编过，但矩阵乘核 371 毫秒变 460 毫秒。"
               "右：零拷贝版，块直接按 16 行声明，多出的 4 行落在数组外、不搬；显存里这一维本来就补齐到 16 行，搬的字节不变，能直接折叠。只开 3D 分组矩阵乘 4.027 到 3.796 秒，少 5.7%，逐位。")
    y0 = f.header("每个 token 12 行，不是 8 的倍数：块按 16 行声明，多出的 4 行不搬",
                  "每一小横条是一行（128 个 bf16）；灰格线每 8 行一条：实测能折叠的界线；虚线行在数组之外",
                  [(BL, "真实的 12 行"), (OR, "拷进暂存的那份"), ("#fde7c9", "暂存里补的空行"), (LGY, "显存里本来就有的补齐"), (GR, "能折叠")])
    PH = 470
    py = f.panel(0, y0, W, PH, "一个 token 的专家潜变量：1536 ＝ 12 行 × 128", BL)
    RW, RHh = 220, 16                 # 一行 220 px 宽、16 px 高

    def block(x, y, nreal, ndecl, col, pad_col=None, dash_extra=True):
        for r in range(ndecl):
            yy = y + r * (RHh + 2)
            if r < nreal:
                f.box(x, yy, RW, RHh, col, col, 2)
            elif pad_col:
                f.box(x, yy, RW, RHh, pad_col, pad_col, 2)
            else:
                f.box(x, yy, RW, RHh, "none", GY2, 2, dash="4,3" if dash_extra else None)
        # 8 行格线
        for r in range(0, max(ndecl, 16) + 1, 8):
            yy = y + r * (RHh + 2) - 1
            f.line(x - 16, yy, x + RW + 16, yy, GY, 1.6, dash="2,3", arrow=False)

    top = py + 80
    cx = (110, 560, 1010)
    # 左：12 行
    f.t(cx[0], py + 50, "原样：每 token 12 行", INK, True, 16)
    block(cx[0], top, 12, 12, BL)
    f.t(cx[0] + RW + 26, top + 8 * 18 + 5, "8", GY, True, 14)
    f.t(cx[0] + RW + 26, top + 16 * 18 + 5, "16", GY, True, 14)
    f.t(cx[0], top + 16 * 18 + 36, "12 停在两条格线中间（不是 8 的倍数）→ 折叠被拒", RD, True, 15)
    f.t(cx[0], top + 16 * 18 + 62, "实测能折：8、16、24、40、56", GY, False, 14)
    # 中：v1
    f.t(cx[1], py + 50, "第一版：拷进 16 行的暂存", INK, True, 16)
    block(cx[1], top, 12, 16, OR, pad_col="#fde7c9")
    f.line(cx[0] + RW + 60, top + 100, cx[1] - 30, top + 100, OR, 2.2)
    f.t((cx[0] + RW + 60 + cx[1] - 30) / 2.0, top + 90, "多拷一遍", OR, True, 14, "middle")
    f.t(cx[1], top + 16 * 18 + 36, "能编过，矩阵乘核 %d → %d 毫秒" % (a, b), "#b06000", True, 15)
    f.t(cx[1], top + 16 * 18 + 62, "多出约 90 毫秒，吃掉一大截收益", GY, False, 14)
    # 右：v2
    f.t(cx[2], py + 50, "零拷贝：块直接按 16 行声明", INK, True, 16)
    block(cx[2], top, 12, 16, BL)
    for r in range(12, 16):          # 数组外：显存里本来就有的补齐，不搬
        f.box(cx[2], top + r * 18, RW, RHh, LGY, GY2, 2, dash="4,3")
    f.path("M %d %d H %d V %d H %d" % (cx[2] - 14, top, cx[2] - 26, top + 16 * 18 - 2, cx[2] - 14), GR, 2.4, arrow=False)
    f.t(cx[2] - 34, top + 8 * 18 + 6, "✓", GR, True, 18, "end")
    f.path("M %d %d H %d V %d H %d" % (cx[0] - 14, top, cx[0] - 26, top + 12 * 18 - 2, cx[0] - 14), RD, 2.4, arrow=False)
    f.t(cx[0] - 34, top + 6 * 18 + 6, "✕", RD, True, 18, "end")
    f.t(cx[2] + RW + 14, top + 13 * 18 + 6, "数组外，", GY, True, 13.5)
    f.t(cx[2] + RW + 14, top + 14 * 18 + 10, "不搬", GY, True, 13.5)
    f.t(cx[2], top + 16 * 18 + 36, "显存里这一维本来就补齐到 16 行", GR, True, 15)
    f.t(cx[2], top + 16 * 18 + 62, "搬的字节不变 → 直接折叠", GR, True, 15)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "只开 3D 分组矩阵乘：%.3f → %.3f 秒（−%.1f%%），和基线逐位" % (N.V2_RESULT[0], N.V2_RESULT[1], cut), [])
    yb = f.src(yb + 10,
               "实测：矩阵乘核里有一步布局变换，要把显存里的块看成平铺的 32 位二维数组；编译器只在每 token 行数是 8 的倍数（按块自身类型的行数算）时允许折叠；8 是最小复现试出来的界线，不是从存储分块推出来的。专家潜变量 1536 ＝ 12 × 128，12 不满足。"
               "最小复现里 bf16 每 token 24 行照样能编，所以界线按块自身类型算，不按 32 位视图的行数（报错里看到的「每 token 6 行」是 32 位视图下的现象）。改分块大小、转置权重都编不过，换 1024、2048 维就过。",
               "第一版（暂存拷贝）：能编过，但分组矩阵乘核 371 → 460 毫秒，另有约 27 毫秒布局拷贝。零拷贝版：块按 16 行声明，数组只有 12 行，块搬运只搬真实的 12 行；显存里 bf16 这一维本来就补齐到 16 行。"
               "上卡同代码只开 3D 分组矩阵乘 4.027 → 3.796 秒，19 步 loss 与梯度范数和基线逐位（顺带从硬件上证实新的布局变换是对的）；派发也换 3D 那一项从第 0 步起不逐位、也不更快，没进基线。"
               "图里的 16 行声明画法是示意：灰色补齐表示显存里块的物理补齐，不是真的多存了数据。")
    f.save("fig8b-flash-3d.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ⑤ 字节一样，行多 4 倍
# ═══════════════════════════════════════════════════════════════════════
def fig_rows():
    assert N.ROWS_X == N.WIDTH_X == 4 and N.ACT_X == 3.0
    assert N.SORT_SLOTS == 4 * 262144
    import topic08b_numbers as NM
    assert NM.MC_HIDDEN == 6144                     # 「每行 6144（隐藏维）」：主线隐藏维
    f = Fig(W, "上排：派发的两块长方形，横向是行数、竖向是行宽。主线 R 行乘 6144 宽，flash 4R 行乘 1536 宽，面积也就是派发字节一样；"
               "行数 4 倍等于每设备 token 2 倍乘每 token 挑的专家 2 倍。下排：激活缓冲开到平均负载的 4 倍，平均只有约四分之一是有效行（实色），"
               "主线 4R 行乘 4096（门加上投影），flash 16R 行乘 3072，面积 3 倍，实测耗时 3.2 倍。右下：每层路由槽位 1,048,576 对 262,144，排序整项时间 4.5 倍。")
    y0 = f.header("字节一样，行多 4 倍：flash 慢在按行算的那部分",
                  "横向 ＝ 每行多宽，竖向 ＝ 行数；面积 ＝ 要搬或要算的量。上下两排各用自己的比例尺",
                  [(BL, "主线 Hy4"), (OR, "Hy4 flash"), (LGY, "缓冲里的空位")])
    # 上排：派发
    PH = 322
    py = f.panel(0, y0, W, PH, "派发／合并：每设备每层", BL)
    # 横向 ＝ 每行多宽，竖向 ＝ 行数（第二轮评审：原来宽标在竖边上，被读成高）
    RU = 44.0                            # R 行 → 44 px
    wk = 480.0 / 6144                    # 横向：6144 → 480 px
    xm, xf, yb_ = 130, 820, py + 250
    for (x, rows, width, col, tcol, nm, wl) in ((xm, 1, 6144, BL, BL, "主线", "每行 6144（隐藏维）"),
                                               (xf, 4, 1536, OR, "#b06000", "flash", "每行 1536（专家潜变量）")):
        w_, h_ = width * wk, rows * RU
        f.box(x, yb_ - h_, w_, h_, col, col, 3)
        # 横向尺寸箭头（每行多宽）
        ya = yb_ - h_ - 14
        f.line(x + w_ / 2.0, ya, x + w_ - 2, ya, tcol, 1.6)
        f.line(x + w_ / 2.0, ya, x + 2, ya, tcol, 1.6)
        f.t(x + w_ / 2.0, ya - 10, wl, tcol, True, 15, "middle")
        # 竖向尺寸箭头（行数）
        xa = x - 16
        f.line(xa, yb_ - h_ / 2.0, xa, yb_ - h_ + 2, tcol, 1.6)
        f.line(xa, yb_ - h_ / 2.0, xa, yb_ - 2, tcol, 1.6)
        f.t(xa - 8, yb_ - h_ / 2.0 + 5, "%s 行" % ("R" if rows == 1 else "%dR" % rows), tcol, True, 15, "end")
        f.t(x, yb_ + 26, nm, tcol, True, 15)
    f.t(680, yb_ - 70, "＝", INK, True, 40, "middle", big=True)
    f.t(680, yb_ - 36, "面积一样", INK, True, 14, "middle")
    xr = 1030
    f.t(xr, py + 80, "行数 4 倍 ＝", INK, True, 16)
    f.t(xr, py + 112, "每设备 token 2 倍", GY, False, 15)
    f.t(xr, py + 140, "× 每 token 挑的专家 2 倍", GY, False, 15)
    f.t(xr, py + 184, "行宽 1/4 → 字节一样", INK, True, 16)
    f._pan = None
    # 下排：激活缓冲
    PH2 = 326
    y2 = y0 + PH + 18
    py2 = f.panel(0, y2, W, PH2, "激活缓冲（门 ＋ 上投影），开到平均负载的 4 倍", OR)
    RU2 = 9.0                            # R 行 → 9 px
    wk2 = 240.0 / 4096                   # 横向：4096 → 240 px
    yb2 = py2 + 40 + 196
    for (x, rows, width, col, tcol, lab) in ((150, 4, 4096, BL, BL, "主线：每行 4096 × 4R 行"),
                                            (560, 16, 3072, OR, "#b06000", "flash：每行 3072 × 16R 行")):
        w_, h_ = width * wk2, rows * RU2
        f.box(x, yb2 - h_, w_, h_, LINE2, LGY, 3)
        f.box(x, yb2 - h_, w_, h_ / 4.0, col, col, 3)
        f.t(x + w_ + 10, yb2 - h_ + h_ / 8.0 + 5, "有效约 1/4", tcol, True, 13.5)
        f.t(x, yb2 + 26, lab, INK, True, 15)
    f.t(1010, py2 + 80, "面积 %.0f 倍 ＝ 行 4 倍 × 宽 0.75" % N.ACT_X, INK, True, 16)
    f.t(1010, py2 + 112, "实测耗时 %.1f 倍" % N.ACT_TIME_X, "#b06000", True, 16)
    f.t(1010, py2 + 140, "（约 420 对 130 毫秒）", GY, False, 14)
    # 按行的固定开销：排序
    f.t(1010, py2 + 192, "按行的固定开销：排序", INK, True, 15)
    for i, (lab, v, col) in enumerate((("主线", 34.4, BL), ("flash", 155.7, OR))):
        yy = py2 + 206 + i * 30
        f.t(1060, yy + 16, lab, INK, False, 14, "end")
        f.box(1070, yy + 2, v * 1.5, 20, col, col, 3)
        f.t(1070 + v * 1.5 + 8, yy + 17, "%.1f 毫秒" % v, GY, False, 13.5)
    f.t(1010, py2 + 282, "槽位 4 倍，排序时间 %.1f 倍" % N.SORT_X, "#b06000", True, 14)
    f._pan = None
    yb = f.band(y2 + PH2 + 20, "ok", "比缓冲要看「行数 × 行宽」，也要看按行算的固定开销", [])
    yb = f.src(yb + 10,
               "乘法链（本课推导，数字来自 Hugging Face 公开模型卡和两边训练配置）：每设备每微批 token flash 8192、主线 4096（主线是半层测试底座，这是训练配置定的，不是模型属性）；每 token 挑的专家 16 对 8；"
               "路由行数 131,072 对 32,768，4 倍；派发／合并每行宽 1536（flash 的路由专家先把 3072 维压到 1536 维专家潜变量再算）对 6144（主线隐藏维），每层字节两边都是 384 MiB。",
               "激活：flash 专家中间层 1536（门＋上投影 3072），主线 2048（4096），宽 0.75 倍；4 倍缓冲行数 524,288 对 131,072；元素 1.61 G 对 0.54 G，3.0 倍；缓冲大小的逐元素运算实测约 420 对 130 毫秒，3.2 倍。"
               "有效行「约四分之一」是平均：随机权重下最重分片是均衡时的 1.6–2.1 倍，单个分片的有效比例在约 1/4 到约 1/2 之间浮动。图里的有效段按平均画。",
               "排序：每层路由槽位 1,048,576（一个专家并行组 65,536 token × 16）对 262,144，4 倍；每层排序次数两边一样；整项每步 34.4 → 155.7 毫秒，4.5 倍（单次排序按操作数个数是 4.65–5.1 倍）。")
    f.save("fig8b-flash-rows.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ⑥ 省下的，常被等待吃回一截
# ═══════════════════════════════════════════════════════════════════════
def fig_eaten():
    (n1, s1, a1), (n2, s2, a2) = N.EATEN
    assert (s1, a1, s2, a2) == (204, 168, 87, 67)
    v0, v1 = N.HALO_VALS
    assert round(v0 / v1) == 57
    w0, w1, w2 = N.HALO_WAIT_MS
    g, k_self, k_coll = N.DMA_GAIN
    f = Fig(W, "左：三处改动「省下的计算」和「步时实际少的」成对横条：滑窗带状核加边界只发 KV 潜变量，省 204 毫秒、步时少 168；路由排序换打包键，省 87、少 67；"
               "激活只算有效行，绿条画满专家计算少的 227，下面一根同起点，左边 165 留空、右端 62 画粉，是同一项多等的。右：边界交换只发 KV 潜变量，每 token 32,768 个值变 576 个，少 57 倍，交换的耗时却从 44.7 毫秒变成 70（单开）和 61 毫秒（两项一起），不降反升。"
               "右下反例：搬运核那一刀，核自己省 0.28 秒，集合通信变快又多拿 0.26 秒。")
    y0 = f.header("省下的计算，常被下一个同步点等回去一截",
                  "左栏前两行：省下的计算 vs profile 中位步少的（毫秒），第三行只拆同一项；右：边界交换搬的字节和等的时间",
                  [(GR, "省下的计算"), (BL, "步时少的（profile）"), (LRD, "等待（被等回去的）"), (GY2, "搬的值")])
    PH = 424                     # 第三行改成两根条（R33），多 24
    py = f.panel(0, y0, 760, PH, "省下的 vs 实际少的", GR)
    X0, SC = 230, 1.6
    pairs = (("带状核＋只发 KV 潜变量", s1, a1), ("路由排序换打包键", s2, a2))
    for i, (lab, s, a) in enumerate(pairs):
        yy = py + 30 + i * 108
        f.t(X0 - 14, yy + 34, lab, INK, True, 14.5, "end")
        f.box(X0, yy + 8, s * SC, 24, GR, GR, 3)
        f.t(X0 + s * SC + 8, yy + 26, "省 %d" % s, "#0d652d", True, 14)
        f.box(X0, yy + 40, a * SC, 24, BL, BL, 3)
        f.box(X0 + a * SC, yy + 40, (s - a) * SC, 24, LRD, LRD, 3)
        f.t(X0 + s * SC + 8, yy + 58, "少 %d（差 %d）" % (a, s - a), BL, True, 14)
    # 激活只算有效行：只拆得出同一项（计算少 227、这一项的等待多 62），没有「一步实际少」那根，单独一行、换样式
    yy = py + 30 + 2 * 108
    f.line(24, yy - 6, 736, yy - 6, LINE, 1, arrow=False)
    f.t(24, yy + 20, "另一种拆法：激活只算有效行，只看同一项（更早一版基线上拆的）", INK, True, 14.5)
    # 与前两行同画法（R33 图审）：粉画进绿条范围的右端；左边 165 留空，这一拆法没量步时，不画蓝
    f.box(X0, yy + 30, N.ACT_SAVED_MS * SC, 24, GR, GR, 3)                          # 绿画满：计算少的总量
    f.t(X0 + N.ACT_SAVED_MS * SC + 8, yy + 48, "省 %d" % N.ACT_SAVED_MS, "#0d652d", True, 14)
    f.box(X0, yy + 62, N.ACT_NET_MS * SC, 24, "#ffffff", LINE2, 3)                  # 留空：没量
    f.box(X0 + N.ACT_NET_MS * SC, yy + 62, N.ACT_WAIT_MS * SC, 24, LRD, LRD, 3)     # 右端粉：同一项多等的
    f.t(X0 + N.ACT_SAVED_MS * SC + 8, yy + 80, "等待多 %d" % N.ACT_WAIT_MS, "#c5221f", True, 14)
    f.t(X0 - 14, yy + 64, "同一项", INK, True, 14.5, "end")
    f.t(X0, yy + 108, "计算少 %d、这一项的等待多 %d" % (N.ACT_SAVED_MS, N.ACT_WAIT_MS), INK, True, 14)
    f.t(24, py + PH - 44, "派发、norm、滑窗那几处等待另外还各多 20–43 毫秒", GY, False, 13.5)
    f._pan = None
    # 右：边界交换
    xr = 780
    py_r = f.panel(xr, y0, W - xr, PH, "边界交换只发 KV 潜变量", RD)
    rs = 400.0
    f._pan = (None, y0 + PH)
    bx, bs = xr + 150, 400.0 / 32768
    f.t(bx - 12, py_r + 52, "每 token 搬", INK, True, 14, "end")
    f.box(bx, py_r + 34, v0 * bs, 22, LGY, LGY, 3)
    f.t(bx + v0 * bs - 6, py_r + 50, format(v0, ","), INK, True, 13.5, "end")
    f.box(bx, py_r + 62, max(v1 * bs, 3), 22, GY2, GY2, 2)
    f.t(bx + 14, py_r + 79, "%d 个值，少 %d 倍" % (v1, round(v0 / v1)), INK, True, 14)
    ws = 3.6
    f.t(bx - 12, py_r + 132, "交换耗时", INK, True, 14, "end")
    for i, (lab, v) in enumerate((("改前", w0), ("单开", w1), ("两项一起", w2))):
        yy = py_r + 114 + i * 30
        # 等待一律粉色；涨了的两根加红描边 ＋ ↑，不换填充色（R23 图审）
        f.box(bx, yy, v * ws, 22, LRD, RD if i else LRD, 3, sw=1.8 if i else 1)
        f.t(bx + v * ws + 8, yy + 16, "%s %s 毫秒%s" % (lab, ("%.1f" % v).rstrip("0").rstrip("."), " ↑" if i else ""), INK if i else GY, i > 0, 13.5)
    f.t(xr + 20, py_r + 230, "等待不降反升：时间从完成端挪到了发起端", RD, True, 15)
    f.t(xr + 20, py_r + 256, "等的是对端走到同一个点，不是带宽", GY, False, 14)
    f.t(xr + 20, py_r + 280, "（单机上同样的交换每层只露 0.25 毫秒）", GY, False, 13.5)
    # 反例
    f.line(xr + 20, py_r + 300, W - 20, py_r + 300, LINE, 1, arrow=False)
    f.t(xr + 20, py_r + 326, "反例：搬运核那一刀反过来多拿了", INK, True, 14.5)
    rx = xr + 20
    f.box(rx, py_r + 338, k_self * rs, 20, GR, GR, 3)
    f.box(rx + k_self * rs, py_r + 338, k_coll * rs, 20, LGR, LGR, 3)
    f.t(rx + k_self * rs / 2.0, py_r + 353, "核自己 %.2f" % k_self, "#fff", True, 13.5, "middle")
    f.t(rx + (k_self + k_coll / 2.0) * rs, py_r + 353, "白送 %.2f" % k_coll, "#0d652d", True, 13.5, "middle")
    f.t(rx + g * rs + 10, py_r + 353, "＝ profile 少 %.2f 秒" % g, INK, True, 14)
    f._pan = None
    yb = f.band(y0 + PH + 20, "ok", "每项都要同批实测，不能拿单项收益相加：调度一变，等待会挪走，也会被盖回去", [])
    yb = f.src(yb + 10,
               "实测（profile 拆账）：滑窗带状核＋边界只发 KV 潜变量，注意力计算省 204 毫秒，profile 步时只少 168（日志 −164），其他计算另少约 20、等待合计多约 56 毫秒（集中在专家和 norm 两个同步点），差的 36 是净值；"
               "路由排序换打包键，排序项少 87 毫秒，中位步只少 67，稠密层权重收集的等待 54 → 95 毫秒，其余差额没拆；激活只算有效行，专家计算少 227 毫秒，同一项等待多 62，派发／norm／滑窗等待各多 20–43 毫秒；这一行拆的是更早一版基线上的 profile，跟一夜那一刀的 −6.8%（3.479 → 3.243 秒）不是同一对。"
               "留一消融：存下合并规约的输出、只发 KV 潜变量、分块手调三项叠加后的贡献只剩单加时的约 0.7 倍。",
               "边界交换：滑窗层是 MLA，K/V 都由 512 维潜变量上投影出来；原来跨分片交换展开后的 K/V（每 token 64 头 × 每头 512（K 256，含每头复制一份的 64 维位置部分；V 256）＝ 32,768 个值），改成交换每 token 的 512 维潜变量＋共享的位置分量（576 个值），32,768 ÷ 576 ≈ 57。"
               "交换耗时 44.7 → 70.2 ／ 61.1 毫秒（单开／两项一起）。TPU 上集合通信的发起这一步也会等对端准备好收（从 profile 看），所以等待能落在发起上。「是各分片进度不齐」是推断；「不是带宽」有单机对照支撑（同样的交换单机每层只露 0.25 毫秒）。",
               "反例：搬运核那一刀，profile 两格差 0.54 秒，核自己省 0.28，集合通信变快多拿约 0.26（机理推断）；优化器专家在前叠加后的贡献是单加时的 1.2 倍。所以图里说「常常」，不说「每处」。")
    f.save("fig8b-flash-eaten.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ⑦ 数对不上，先问三个问题
# ═══════════════════════════════════════════════════════════════════════
def fig_bitwise():
    fa, fb = N.EP4_FAKE
    ta, tb = N.EP4_TRUE
    fake, true_ = pct(fa, fb), -pct(ta, tb)
    assert abs(fake - 9.4) < 0.05 and abs(true_ - 1.2) < 0.05
    assert N.LEAVES == 133 and N.HOST_CLEAN == 6 and N.REDUCE_TOKENS == 8192
    f = Fig(W, "一条从上到下的判断流程，三个问题各配一个例子。一：第 0 步 loss 就不同？先查是不是同一个起点：随机初值随切法变时，两格第 0 步差 2.3e-2，"
               "看着快 9.4% 的切法，换成跟切法无关的初值后反而慢 1.2%。二：同一份产物复跑也不逐位？先排除输入和环境，再查竞争或硬件：三次不逐位都落在同一台主机上，其余 6 组复本全部逐位，判为硬件，那台机上的格作废。"
               "三：复跑各自逐位、只有换开关才分叉？是确定性的程序差异：给每个梯度叶子算按位指纹，133 个叶子里只有一个不同，是一颗每设备对 8192 个 token 的 FP32 规约，"
               "两边计算体在 HLO 里逐字相同，只差输入放在显存还是提前拷进片上暂存，加法顺序跟着变（推断）。钉死一处还会冒出别处。第三问答是之后再分一叉：分叉的叶子是你改的那处，就是改动本身改了数值；不是，就是放置或调度换了加法顺序，按改求和顺序过两道轻检查。")
    y0 = f.header("数对不上，先问三个问题：起点一样吗？复跑逐位吗？换开关才分叉吗？",
                  "从上往下问，「是」就往右看那一格的例子；第三问答「是」，还要再分一叉：分叉的叶子是不是你改的那处",
                  [(RD, "不逐位"), (GR, "逐位"), (BL, "该怎么判")])
    PH = 764
    py = f.panel(0, y0, W, PH, "三个问题，三个实际碰到的例子", BL)
    QX, QW, QH = 30, 380, 92
    EX = 470
    qs = ("第 0 步 loss 就不同？", "同一份产物复跑也不逐位？", "复跑各自逐位，换开关才分叉？")
    ans = ("先查是不是同一个起点", "输入环境、竞争或硬件", "确定性的程序差异")
    ys = (py + 30, py + 228, py + 418)
    for i in range(3):
        y = ys[i]
        f.box(QX, y, QW, QH, "none", BL, 10, sw=1.8)
        f.badge(QX + 14, y + 14, i + 1, BL)
        f.t(QX + 52, y + 36, qs[i], INK, True, 16)
        f.t(QX + 52, y + 68, "是 → " + ans[i], BL, True, 15)
        f.line(QX + QW, y + QH / 2.0, EX - 14, y + QH / 2.0, BL, 1.8)
        if i < 2:
            f.line(QX + QW / 2.0, y + QH, QX + QW / 2.0, ys[i + 1] - 4, GY2, 1.8)
            f.t(QX + QW / 2.0 + 10, (y + QH + ys[i + 1]) / 2.0 + 5, "不是", GY, False, 14)
    # 第三问「是」下面再分一叉（替掉原来接不上的「三个都不是」终点框）
    y4 = py + 628
    f.line(QX + QW / 2.0, ys[2] + QH, QX + QW / 2.0, y4 - 4, BL, 1.8)
    f.t(QX + QW / 2.0 + 10, (ys[2] + QH + y4) / 2.0 + 5, "是", BL, True, 14)
    f.box(QX, y4, QW, QH, "none", BL, 10, sw=1.8)
    f.t(QX + 24, y4 + 38, "分叉的叶子，", INK, True, 16)
    f.t(QX + 24, y4 + 66, "是你改的那处吗？", INK, True, 16)
    ob = ((y4 - 2, 40, "是 → 改动本身改了数值", INK),
          (y4 + 50, 44, "不是 → 放置或调度换了加法顺序 → 按「改求和顺序」过两道轻检查", BL))
    for (oy, oh, txt, tc) in ob:
        f.box(EX, oy, W - EX - 30, oh, "none", BL, 8, sw=1.4)
        f.t(EX + 16, oy + oh / 2.0 + 6, txt, tc, True, 15)
    f.path("M %d %d H %d" % (QX + QW, y4 + QH / 2.0, QX + QW + 20), BL, 1.8, arrow=False)
    for (oy, oh, _t, _c) in ob:
        f.path("M %d %d V %d H %d" % (QX + QW + 20, y4 + QH / 2.0, oy + oh / 2.0, EX - 4), BL, 1.8)
    # 例 1：EP4 假收益
    y = ys[0]
    f.t(EX, y + 8, "两种切法，起点随切法变：第 0 步就差 %.1e" % N.EP4_LOSS0, INK, True, 14.5)
    BX, BS = EX + 190, 90.0
    rows1 = (("起点随切法变", fa, fb, GY2, "看着快 %.1f%%（假的）" % fake), ("起点跟切法无关", ta, tb, GY2, "其实慢 %.1f%%" % true_))
    for j, (lab, a, b, col, res) in enumerate(rows1):
        yy = y + 30 + j * 78
        f.t(BX - 14, yy + 34, lab, INK, True, 14, "end")
        f.box(BX, yy + 6, a * BS, 22, LGY, LGY, 3)
        f.t(BX + a * BS + 8, yy + 22, "原切法 %.3f" % a, GY, False, 13.5)
        f.box(BX, yy + 34, b * BS, 22, col, col, 3)
        f.t(BX + b * BS + 8, yy + 50, "新切法 %.3f 秒 · %s" % (b, res), INK, True, 13.5)
    # 例 2：主机
    y = ys[1]
    f.t(EX, y + 8, "同一份产物复跑：哪台主机上不逐位", INK, True, 14.5)
    hx = EX
    for h in range(4):
        xx = hx + h * 220
        bad = h == 1
        f.box(xx, y + 24, 200, 108, "none", RD if bad else LINE, 8, sw=1.8 if bad else 1)
        f.t(xx + 100, y + 48, "主机 %s" % "ABCD"[h], RD if bad else GY, bad, 14, "middle")
        n = 3 if bad else (2 if h != 3 else 2)
        for q in range(n):
            col = RD if bad else GR
            f.box(xx + 22 + q * 58, y + 66, 40, 40, col if bad else "#e6f4ea", col, 6, sw=1.6)
            f.t(xx + 42 + q * 58, y + 92, "✕" if bad else "✓", "#fff" if bad else GR, True, 16, "middle")
    f.t(EX, y + 160, "三次不逐位都在同一台机上、其余 %d 组全部逐位 → 判为硬件，那台机上的格作废" % N.HOST_CLEAN, RD, True, 14.5)
    # 例 3：133 个叶子
    y = ys[2]
    f.t(EX, y + 8, "每个梯度叶子算按位指纹（跟加法顺序无关）：%d 个里只有一个不同" % N.LEAVES, INK, True, 14.5)
    for q in range(N.LEAVES):
        r_, c_ = divmod(q, 45)
        xx = EX + c_ * 19
        yy = y + 22 + r_ * 19
        bad = q == 97
        f.box(xx, yy, 14, 14, RD if bad else "#e6f4ea", RD if bad else GR, 3, sw=1.6 if bad else 1)
    # 那一颗规约：同一计算体，输入位置不同
    ry = y + 92
    f.t(EX, ry + 22, "那一颗：每设备对 %d 个 token 的 FP32 规约" % N.REDUCE_TOKENS, INK, True, 14.5)
    for j, (lab, col) in enumerate((("输入在显存", GY2), ("输入提前拷进片上暂存", GY2))):
        xx = EX + j * 330
        f.box(xx, ry + 36, 120, 34, "none", col, 6, sw=1.6)
        f.t(xx + 60, ry + 58, "同一个计算体", col, True, 13.5, "middle")
        f.t(xx + 130, ry + 58, lab, col, True, 14)
    f.t(EX, ry + 100, "HLO 逐字相同，加法顺序跟着放置变（推断）；钉死一处还会冒出别处", INK, True, 14.5)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "先排除起点和硬件，剩下的不逐位才是程序差异；程序差异也不一定是你改的那一处", [])
    yb = f.src(yb + 10,
               "例一（实测）：随机数用快速实现时（JAX 文档写明：rbg 类实现为按分片高效生成，值随分片变；默认的 threefry 不变，所以不是 bug），随机初值随设备网格形状变，专家并行 4 和 8 两格第 0 步 loss 就差 2.3e-2，路由分布不同，「快 9.4%」（4.756 → 4.309 秒）是假象；"
               "换成确定性实现后第 0 步只差 1.4e-4，专家并行 4 是 4.277 对 4.226 秒，慢 1.2%，不采用。",
               "例二（实测）：同一份离线产物（校验和核过）、同一份配置复跑，有一份从第 0 步起不逐位（第 0 步 loss 差约 9.5e-7）；先排除了输入、运行库和运行时参数。又出现两次后对照节点表：三次都落在同一台主机上，"
               "不在这台机上的同产物复本 6 组全部逐位。结论措辞是「判为硬件」：没有对那台机做单独硬件诊断。图里的主机 A–D 和每台上的复本格数是示意。",
               "例三：激活只算有效行的核本身对原实现逐位（单测穷举所有 bf16 值），上卡却从第 2 步起分叉；同产物复跑两边各自逐位。逐叶按位指纹（把 FP32 位模式当整数求和，与顺序无关）开／关各跑 6 步："
               "第 0、1 步 133 个叶子里只有一个小参数梯度不同；对应最终程序里这颗规约开／关两边的 HLO 计算体逐字相同（往下生成代码那一层没比），只差输入是直接读显存还是被提前异步拷进片上暂存。"
               "「开关改了显存压力和调度、编译器换了这颗小规约的放置、加法顺序跟着变」是推断，单机上没法强制放置来复现。钉死这一处后梯度叶子全部逐位、差异挪到优化器更新里，所以不再逐个钉。"
               "红格的位置是示意。")
    f.save("fig8b-flash-bitwise.svg", yb + 14)


# ═══════════════════════════════════════════════════════════════════════
# ⑧ 把路由摆匀：少的几乎全是等待
# ═══════════════════════════════════════════════════════════════════════
def fig_balance():
    t0, t1 = N.BAL_MS
    w0, w1 = N.BAL_WAIT
    assert (N.BAL_DROP, N.BAL_WAIT_DROP, N.BAL_SYNC_DROP) == (447, 422, (110, 109, 107))
    segs = [(nm, a, aw, b, bw) for nm, a, aw, b, bw in N.BAL_ITEMS] + [("其余", N.BAL_REST[0], N.BAL_REST_WAIT[0], N.BAL_REST[1], N.BAL_REST_WAIT[1])]
    assert abs(sum(s[1] for s in segs) - t0) < 0.05 and abs(sum(s[3] for s in segs) - t1) < 0.05
    assert abs(sum(s[2] for s in segs) - w0) < 0.05 and abs(sum(s[4] for s in segs) - w1) < 0.05
    names = ("派发", "norm", "滑窗交换", "MoE 专家", "FSDP", "其余")
    # 配色（R23 图审）：「等」一律粉色斜纹（跟 keys／eaten 的粉＝等通信同一套）；「算」才用分项色。
    # 派发＝fig-lanes 的「token 收发」，同用紫（R33）；橙在 lanes 是专家权重 all-gather，这里不用。
    # norm 用深灰蓝，跟「其余」的浅灰分开（R33）；FSDP 整项是等、分项色只出现在名字上。
    cols = ((PU, "#d7aefb"), ("#5f6b7a", "#c3c9d1"), (CY, "#80deea"), (BL, LBL), ("#37474f", "#b0bec5"), ("#bdc1c6", "#e8eaed"))
    f = Fig(W, "两根横条是同一步（TPU 0 的中位步，按 profile 拆账），按分项从左往右堆：派发、norm 同步点、滑窗边界交换、MoE 专家、FSDP 暴露、其余；每段分项色是算、粉色斜纹是等。"
               "上条是生产路由 3231.6 毫秒，下条是人造完全均衡路由 2785.1 毫秒，按 profile 拆少 447 毫秒，其中等待少 422。"
               "派发、norm 等小参数梯度合成的那条全网格规约、滑窗边界交换三个同步点各少约 110 毫秒（110、109、107），几乎全是等待；"
               "MoE 专家那段的等待（等专家权重收集）247 毫秒变 217，基本没动。")
    y0 = f.header("把路由摆匀（诊断）：按 profile 拆，一步少 447 毫秒，422 是等待",
                  "同一步按分项从左往右堆；分项色 ＝ 在算，粉色斜纹 ＝ 在等；上下两条用浅色梯形连起同一个分项",
                  None)
    f.p.append('<defs><pattern id="fbal-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
               '<line x1="0" y1="0" x2="0" y2="7" stroke="#ffffff" stroke-width="2.6"/></pattern></defs>')
    PH = 352
    py = f.panel(0, y0, W, PH, "TPU 0 的中位步拆账（毫秒，profile），随机权重", BL)
    X0, SC, BH = 150, 0.33, 40
    ya, yb = py + 76, py + 196          # 上条、下条的上沿

    def wait_box(x, y, w):
        f.box(x, y, w, BH, LRD, LRD, 0)
        f.box(x, y, w, BH, "url(#fbal-hatch)", "none", 0)

    xa = xb = X0
    tops, bots = [], []
    for (nm, a, aw, b, bw), (c, lc) in zip(segs, cols):
        for (x, y, tot, wt, acc) in ((xa, ya, a, aw, tops), (xb, yb, b, bw, bots)):
            cw = (tot - wt) * SC
            if cw > 0.5:
                f.box(x, y, cw, BH, c, c, 0)
            if wt * SC > 0.5:
                wait_box(x + cw, y, wt * SC)
            acc.append((x, x + tot * SC))
        # 两条之间的浅色梯形：同一个分项
        f.poly([(xa, ya + BH + 3), (xa + a * SC, ya + BH + 3), (xb + b * SC, yb - 3), (xb, yb - 3)], lc + "66", "none")
        xa += a * SC
        xb += b * SC
    # 分项之间留白缝：相邻两项都是粉色斜纹时（专家的等 ＋ FSDP）也分得开
    for acc, y in ((tops, ya), (bots, yb)):
        for (_x0, x1_) in acc[:-1]:
            f.line(x1_, y - 1, x1_, y + BH + 1, "#ffffff", 2.4, arrow=False)
    # 分项名（上条上方）
    for (x0_, x1_), nm, (c, lc) in zip(tops, names, cols):
        f.t((x0_ + x1_) / 2.0, ya - 10, nm, c if c != "#bdc1c6" else GY, True, 13, "middle")
    f.t(X0 - 12, ya + 26, "生产路由", INK, True, 15, "end")
    f.t(X0 - 12, yb + 26, "摆匀路由", INK, True, 15, "end")
    f.t(tops[-1][1] + 10, ya + 26, "%.1f" % t0, INK, True, 15)
    f.t(bots[-1][1] + 10, yb + 26, "%.1f" % t1, INK, True, 15)
    # 两条之间：三个同步点各少多少，专家、FSDP
    ym = (ya + BH + yb) / 2.0 + 5
    for i, d in ((3, N.BAL_ITEMS[3][1] - N.BAL_ITEMS[3][3]), (4, N.BAL_ITEMS[4][1] - N.BAL_ITEMS[4][3])):
        cx = (tops[i][0] + tops[i][1] + bots[i][0] + bots[i][1]) / 4.0
        f.t(cx, ym, "−%d" % round(d), GY, True, 13.5, "middle")
    # 整步差
    xe0, xe1 = bots[-1][1], tops[-1][1]
    f.line(xe1, ya + BH, xe1, yb + BH, GY2, 1.2, dash="4,3", arrow=False)
    f.t((xe0 + xe1) / 2.0, yb + BH + 22, "−%d（等待 −%d）" % (N.BAL_DROP, N.BAL_WAIT_DROP), INK, True, 14, "middle")
    # 下条下方：三个同步点的括号、专家等待的括号
    yk = yb + BH + 8
    s0, s1 = bots[0][0], bots[2][1]
    f.path([(s0, yk), (s0, yk + 6), (s1, yk + 6), (s1, yk)], RD, 1.4, arrow=False)
    f.t(s0, yk + 28, "派发 −%d · norm −%d · 滑窗 −%d" % N.BAL_SYNC_DROP, RD, True, 14.5)
    f.t(s0, yk + 50, "三个同步点几乎全是等待", RD, True, 14.5)
    ew0 = bots[3][1] - N.BAL_EXP_WAIT[1] * SC
    ew1 = bots[3][1]
    f.path([(ew0, yk), (ew0, yk + 6), (ew1, yk + 6), (ew1, yk)], BL, 1.4, arrow=False)
    f.line((ew0 + ew1) / 2.0, yk + 6, (ew0 + ew1) / 2.0, yk + 46, BL, 1.4, arrow=False)
    f.t((ew0 + ew1) / 2.0 - 30, yk + 66, "等专家权重收集 %.0f → %.0f，基本没动：跟负载无关" % N.BAL_EXP_WAIT, "#174ea6", True, 14.5)
    # 算／等图例（右上角）
    kx, ky = W - 330, py + 22
    for j, (c, _lc) in enumerate(cols[:4]):                 # 任一分项色都是「算」
        f.box(kx + j * 9, ky, 9, 14, c, c, 0)
    f.t(kx + 44, ky + 12, "分项色 ＝ 在算", GY, False, 13.5)
    f.box(kx + 166, ky, 26, 14, LRD, LRD, 0)
    f.box(kx + 166, ky, 26, 14, "url(#fbal-hatch)", "none", 0)
    f.t(kx + 200, ky + 12, "粉斜纹 ＝ 在等", GY, False, 13.5)
    f._pan = None
    yb2 = f.band(y0 + PH + 18, "ok", "摆匀以后，三个同步点的等待几乎没了；还在等的（专家权重收集），才是通信本身", [])
    yb2 = f.src(yb2 + 10,
                "口径：人造完全均衡路由是诊断开关，第 t 个 token 选专家 (t + j·E/k) mod E，每个专家、每个专家分片收到的行数完全相等，其余（top-k、排序、回放）照旧；训练不能这么路由。"
                "随机权重、真实长图文、64 片，同作业 19 步取第 6–15 步中位：生产路由 3.242 秒（有效 19.93%）→ 均衡 2.853 秒（22.65%），−12.0%。随机权重下负载最不均（最大负载比第 0 步 2.34、第 18 步 3.36；均衡恒 1.00），所以这是负载不均代价的上界，只看相对。",
                "拆账来自 profile，只看 TPU 0 的中位步：均衡那根用自己的 profile（2785.1 毫秒）；生产路由那根取同代码、同一份编译程序的另一格 profile（3231.6 毫秒）。所以标题的 447 是 profile 拆账之差，跟日志步时之差 389 毫秒（3.242 → 2.853）不是同一把尺子。括号里是等待：派发 105.4 → 0.3、norm 同步点（编译器把 norm 缩放、门控、q norm 几处小参数梯度合成的一条全网格规约，每步 18 次，每次 6.07 → 0.075 毫秒）110.7 → 1.5、滑窗边界交换 119.8 → 13.2、MoE 专家 247.2 → 217.2，FSDP 暴露 173.3 → 127.2 整项算等待；"
                "「其余」＝ 合计减去这五项（含路由与辅助损失、token 合并、MLA 投影等），它的等待也按两边等待合计 %d、%d 毫秒倒减（本课推导）。"
                "profile 只看得到 TPU 0：最重分片上多出来的计算在别的设备上，这里只看到等待。" % (w0, w1))
    f.save("fig8b-flash-balance.svg", yb2 + 14)


if __name__ == "__main__":
    fig_curve()
    fig_keys()
    fig_dma()
    fig_3d()
    fig_rows()
    fig_eaten()
    fig_bitwise()
    fig_balance()
