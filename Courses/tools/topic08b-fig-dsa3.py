# -*- coding: utf-8 -*-
r"""专题九 · 第十三节「冲 3 倍」的图（2026-11-29 补）。

fig8b-dsa-camp    回答：冲 3 倍这一段走到哪了？—— 256K 从 2.35 倍一刀一刀到 2.60 倍：小核上两刀（散射加深在途加载、top-k 两刀），
                  一个编译器竞争的规避（代价在 ±0.1% 以内），再把两个省换布局的开关接回来；再加三处小项到 2.64 倍，3 倍的线还差约 0.7 秒。
fig8b-dsa-rank    回答：露出的 1057 毫秒到底在等什么？—— 41% 在等最慢的那颗；profile 一直取的是最轻的那颗（rank 0），
                  关键路径在最重的那颗上。
fig8b-dsa-link    回答：剩下属于通信的露出，能不能靠换小核、换次序省掉？—— 大集合通信已经贴着芯片间链路的上限；
                  小核队列里排在前面的，多半是同类操作自己的链：是吞吐问题，不是插队问题。
fig8b-dsa-window  回答：跨层预取的那 6 毫秒放哪？—— S 层反向一层分三段，小核 0 在中段只忙三成多，放得下；放进头尾就会挤掉自己的散射和规约。
                  结论：放进去露出少了 66 毫秒，主核计算多了 175 毫秒，不采用。
fig8b-dsa-scale   回答：放大以后还成立吗？—— 256K 从 64 片到 1024 片，弱扩展 91.3%；1M 正式配置 64 片一步 8.19 秒（合成挑选）。

刻意没画的：台阶之间跨作业，图里不画「整体快了多少」的大箭头，每一格的倍数各对自己作业里的稠密。
⛔ 数字全部 import 自 topic08b_num_dsa3.py，断言在那边。不写内部代码名、运行库版本、开关名、机器名、桶路径。
"""
import topic08_figfont  # noqa: F401
from topic03_draw import Fig, BL, OR, GR, RD, GY, INK, GY2, LINE, LINE2, PU, CY
Fig.BAND_KEEP_LINES = 0
import topic08b_num_dsa3 as D

W = 1400
LBL = "#a8c7fa"


def fig_camp():
    C = D.CAMP + (D.CAMP3,)
    # 绿竖线按最后一格的同作业稠密画；各行倍数按各自作业的稠密 —— 第一行若拿竖线量，差多少（R23 图审第 15 条）
    vline_off = round(D.TARGET3_NOW - C[0][2] / 3, 2)
    assert vline_off == 0.04, vline_off
    f = Fig(W, "256K 整模型冲 3 倍这一段，一步多少秒、对同作业稠密快几倍：四个长度一套配置 6.518 秒 2.35 倍；"
               "梯度按 key 加回（dKV 散射）在途加载 2 到 4 份 6.318 秒 2.42 倍；top-k 子核错开 6.209 秒 2.46 倍；top-k 第二级收集并进核 6.197 秒 2.49 倍；"
               "关掉小标量跨指令进 SMEM 6.195 秒，代价在 ±0.1% 以内；单开反向矩阵乘直接读转置 6.127 秒、单开专家维切 FSDP 5.951 秒（两行画成空心细条，是单开对照）；两个开关一起 5.915 秒 2.60 倍；再加三处小项 5.845 秒约 2.64 倍，这一行的稠密取上一批同配置作业。"
               "3 倍要约 5.15 秒。每一格各对自己作业里的稠密（最后一行除外），台阶之间跨作业。下：四个长度接回两个开关前后，32K 0.98 到 1.05 倍、64K 1.23 到 1.32、128K 1.67 到 1.76、256K 2.49 到 2.60。")
    y0 = f.header("冲 3 倍：256K 从 2.35 倍走到约 2.64 倍，离 3 倍还差约 0.7 秒",
                  "每一行是一步（秒，条从 5 秒画起），右边是对同一作业里稠密的倍数（最后一行除外：稠密取上一批）；空心细条是单开对照、不是台阶；绿虚线是 3 倍（同作业稠密 ÷ 3）",
                  [(LBL, "起点：四个长度一套配置"), (PU, "小核上的核"), (GY2, "规避编译器竞争"), (BL, "省掉换布局的两个开关"), (OR, "三处小项"), (GR, "3 倍")])   # R15：补第一根浅蓝条
    PH = 60 + 52 * len(C)
    py = f.panel(0, y0, W, PH, "Ⓐ 每一刀之后的一步", BL)
    X0, B0, SC = 430, 5.0, 520.0
    cols = (LBL, PU, PU, PU, GY2, BL, BL, BL, OR)
    for i, ((lab, s, d), col) in enumerate(zip(C, cols)):
        yy = py + 34 + i * 52
        lab = {"四个长度一套配置（第十二节）": "四个长度一套配置（延伸阅读第十二节）",
               "关掉小标量跨指令进 SMEM": "规避编译器竞争（关掉小标量跨指令传递）",
               "dKV 散射在途加载 2 → 4 槽": "梯度按 key 加回：在途加载 2 → 4 份"}.get(lab, lab)   # R48：主线不出 dKV、槽   # R46 A9：主线不指折叠、不出未定义的 SMEM
        f.t(X0 - 14, yy + 21, lab, INK, i in (0, 7, 8), 14, "end")
        if i in (5, 6):               # 两个开关各自单开：空心细条，跟台阶区分
            f.box(X0, yy + 11, (s - B0) * SC, 14, "none", col, 3, sw=1.6)
        else:
            f.box(X0, yy + 4, (s - B0) * SC, 28, col, col, 3)
        f.t(X0 + (s - B0) * SC + 10, yy + 23, ("%.3f 秒　≈%.2f×（稠密取上一批）" if i == 8 else "%.3f 秒　%.2f×") % (s, d / s), {7: BL, 8: OR}.get(i, GY if i else INK), i in (7, 8), 14)
    xt = X0 + (D.TARGET3_NOW - B0) * SC
    f.line(xt, py + 26, xt, py + PH - 44, GR, 2.4, dash="5,3", arrow=False)
    f.t(xt - 6, py + 22, "3 倍 ≈ %.2f 秒" % D.TARGET3_NOW, GR, True, 13.5, "end")
    f._pan = None
    # Ⓑ 四个长度：接回两个开关前后（关掉小标量进 SMEM 的底座上，同作业）
    PH2 = 232
    y2 = py + PH + 18
    py2 = f.panel(0, y2, W, PH2, "Ⓑ 四个长度：接回两个开关前后，对同作业稠密快几倍", BL)
    ax0, ax1 = 200, W - 120
    X = lambda v: ax0 + (v - 0.8) / 2.0 * (ax1 - ax0)
    for v in (1.0, 1.5, 2.0, 2.5):
        f.line(X(v), py2 + 34, X(v), py2 + PH2 - 56, GY if v == 1.0 else LINE2, 1.4 if v == 1.0 else 1, dash="5,4" if v == 1.0 else None, arrow=False)
        f.t(X(v), py2 + PH2 - 38, ("%.1f×　打平" if v == 1.0 else "%.1f×") % v, GY, v == 1.0, 12.5, "middle")
    for i, k in enumerate(("32K", "64K", "128K", "256K")):
        yy = py2 + 50 + i * 36
        a_, b_ = D.LEN_CDM_X[k]
        f.t(ax0 - 16, yy + 6, k, INK, True, 14, "end")
        f.line(X(a_), yy + 1, X(b_), yy + 1, BL, 2.4, arrow=True)
        f.box(X(a_) - 5, yy - 4, 10, 10, LBL, LBL, 5)
        f.t(X(a_) - 10, yy + 6, "%.2f" % a_, GY, False, 13, "end")
        f.t(X(b_) + 12, yy + 6, "%.2f" % b_ + ("　第一次快过稠密" if k == "32K" else ""), BL, True, 13.5)
    f._pan = None
    PH = PH + 18 + PH2
    yb = f.band(py + PH + 20, "ok", "小核上的三刀都逐位、合计约 −0.32 秒；接回两个省换布局的开关再 −0.28 秒，32K 第一次快过稠密；再加三处小项到约 2.64 倍，还差约 0.7 秒", [])
    yb = f.src(yb + 10,
               "实测（256K，64 片 v7x，上下文并行 16 × FSDP 8，每设备 16K token，回放公开的 Hy4 预览版真实挑选、全层蒸馏；每格稠密与稀疏同一作业，第 12–21 步中位）："
               "同作业稠密依次 15.321（前两行）、15.303、15.433、15.403 秒（第五到八行）。第二到四行对上一行 24 步逐位；"
               "第六到八行不逐位（改了累加顺序或切法；转置开关过了两道轻检查，第十节）；两个开关一起复跑 3 次 × 100 步逐位。"
               "最后一行三处小项分两批作业量，那一批没带稠密格，稠密取上一批同配置作业的 15.439 秒；同一产物复跑 10 次逐位。",
               "Ⓑ 同作业（关掉小标量进 SMEM 的底座）：稠密 4.706／6.118／9.079／15.403 秒，不开两个开关 4.821／4.970／5.438／6.195 秒，两个都开 4.488／4.640／5.150／5.915 秒；"
               "关这个开关本身的代价在 ±0.1%% 以内。已进推荐配置（两个开关必须和关掉小标量进 SMEM 一起用）。3 倍的线按最新的 256K 稠密 15.439 秒算，差 ＝ 5.845 − 15.439 ÷ 3（本课推导）；各行倍数按各自作业的稠密，拿竖线去量第一行会差约 %.2f 秒。" % vline_off)
    f.save("fig8b-dsa-camp.svg", yb + 14)


def fig_rank():
    S = D.EXP_SPLIT
    f = Fig(W, "上：profile 那颗设备一步露出 1057 毫秒，按等待原因拆成四类（第一类分两段）：直接在等最慢的那颗 369 毫秒，排在这种等待后面 69 毫秒，合计 41%；"
               "小核队列 424 毫秒；依赖（前面的计算不够盖）106 毫秒；发晚（前面的计算够，只是发得晚）89 毫秒。"
               "下：16 个上下文并行 rank 的稀疏注意力负载（回放的真实挑选，两层合计的活段数除以均值），两份文档两条线：rank 0 只有 0.76 和 0.79，"
               "往后涨到 1.06 到 1.08 附近饱和。profile 一直取的就是 rank 0，最轻的那颗。")
    y0 = f.header("露出 1057 毫秒在等什么：41% 在等最慢的那颗；profile 取的又是哪一颗？",
                  "上：一步露出按等待原因拆（毫秒）；下：16 个上下文并行 rank 的稀疏注意力负载（÷ 均值）",
                  [("#c5221f", "等最慢的那颗"), ("#ee675c", "排在它后面"), (OR, "小核队列"), (PU, "依赖"), (GY2, "发晚"), (BL, "Ⓑ 回放文档一"), (LBL, "Ⓑ 回放文档二")])   # R15：Ⓑ 两条线各是哪份文档
    PH1 = 164
    py = f.panel(0, y0, W, PH1, "Ⓐ 一步露出的 1057 毫秒，在等什么", RD)
    X0, SC = 60, (W - 160) / 1057.0
    cols = ("#c5221f", "#ee675c", OR, PU, GY2)
    x = X0
    for (lab, v), col in zip(S, cols):
        f.box(x, py + 50, v * SC, 40, col, col, 2)
        if v * SC > 90:
            f.t(x + v * SC / 2.0, py + 76, "%d" % round(v), "#fff", True, 14, "middle")
        x += v * SC
    f.t(X0, py + 116, "等最慢的那颗 369 ＋ 排在它后面 69 ＝ 438（41%）：推断在关键路径上多半是重的那颗多算的活，不是通信", RD, True, 14)
    f.t(X0 + (438 + 424) * SC + 6, py + 40, "依赖 106　发晚 89", GY, False, 12.5)
    f.t(X0 + 438 * SC + 6, py + 40, "小核队列 424", OR, True, 12.5)
    f._pan = None
    PH2 = 314
    y2 = y0 + PH1 + 18
    py2 = f.panel(0, y2, W, PH2, "Ⓑ 16 个 rank 的稀疏注意力活有多少（两份回放文档，各除以自己的均值）", BL)
    ax0, ax1 = 160, W - 60
    ay0, ay1 = py2 + 230, py2 + 40
    Y = lambda v: ay0 - (v - 0.7) / 0.45 * (ay0 - ay1)
    X = lambda r: ax0 + r * (ax1 - ax0) / 15.0
    for v in (0.7, 0.8, 0.9, 1.0, 1.1):
        f.line(ax0, Y(v), ax1, Y(v), GY if v == 1.0 else LINE2, 1.4 if v == 1.0 else 1, dash="5,4" if v == 1.0 else None, arrow=False)
        f.t(ax0 - 28, Y(v) + 5, "%.1f" % v, GY, False, 12.5, "end")
    for r in range(16):
        f.t(X(r), ay0 + 24, "%d" % r, INK, r in (0, 13), 12.5, "middle")
    f.t(ax1, ay0 + 46, "上下文并行 rank（rank 0 拿着序列最前面那一段）", GY, False, 12.5, "end")
    for key, col in (("d0", BL), ("d1", LBL)):
        v = D.RANK_SEG[key]
        m = sum(v) / 16.0
        pts = [(X(r), Y(x_ / m)) for r, x_ in enumerate(v)]
        f.path(pts, col, 2.6, arrow=False)
        for (px, pyv) in pts:
            f.box(px - 4, pyv - 4, 8, 8, col, col, 4)
    m0 = sum(D.RANK_SEG["d0"]) / 16.0
    f.box(X(0) - 18, Y(D.RANK_SEG["d0"][0] / m0) - 26, 36, 52, "none", RD, 8, sw=2, dash="5,3")
    f.t(X(0) + 34, Y(0.76) + 6, "profile 一直取的这一颗：0.76／0.79", RD, True, 14)
    f.t(X(13), Y(1.082) - 16, "最重 1.08", BL, True, 13, "middle")
    f._pan = None
    yb = f.band(y2 + PH2 + 20, "warn", "关键路径在最重的那颗上：在最轻的那颗上挪开一处等待，等待只会挪到下一条全局集合通信上", [])
    yb = f.src(yb + 10,
               "实测：上图取同作业 profile 中位步 6101 毫秒（主核计算 5009 ＋ 露出 1057 ＋ 空闲约 35；开着转置开关的那一格，撤回它只少了主核上的显式转置，露出基本不变，推断），每一次主核等异步完成都拆成五份、加起来等于这次等待。"
               "「等最慢的那颗」＝ 这次集合通信在小核上的执行时间减去同形状最短的一次；「排在后面」＝ 排在这种正在等的集合通信后面的那段队列。",
               "下图：回放的真实挑选（两份文档 × 两层 × 8 块），每个 rank 两层合计的活段数除以 16 个 rank 的均值（逐层算，rank 0 是 0.74–0.81）。佐证：同一条专家 wo 梯度规约在 F 层 2.20–2.28 毫秒、"
               "在 S 层是 6.5／8.5 毫秒两档，跟着回放的层交替；同一芯片两个设备的稀疏注意力加蒸馏学生 1323／1394 毫秒，差跟负载差对得上。为什么 rank 0 最轻：按首尾配对的切法，rank 0 拿着第 0 段和最后一段，第 0 段的 query 往前几乎没有 key 可挑，而稀疏注意力的活到后段就封顶，首尾配对补不回第 0 段的空。「等最慢的那颗」是单颗设备上的近似：被别的流量挤慢也会算进来，准口径要多颗设备同一步对发起时刻。属于通信的 0.62 秒：小核队列 0.42、依赖 0.11、发晚 0.09。同一颗芯片上的另一个设备晚 2.2 毫秒才发这条规约。重配对还会破坏 indexer 打分核要的「位置之和相等」。")
    f.save("fig8b-dsa-rank.svg", yb + 14)


def fig_link():
    L, Q = D.LINK, D.QUEUE_AHEAD
    f = Fig(W, "左：四条最大的专家集合通信，每颗芯片要收的字节与时间。按芯片间链路的收入上限每芯片 540 到 600 GB/s 算，理论时间是浅色那段；"
               "实测最短：wi 权重收集 4.01 毫秒（理论 3.6 到 4.0），wo 权重收集 2.02（1.8 到 2.0），wi 梯度规约 4.38（约九成），wo 梯度规约 2.20。都贴着上限，"
               "所以权重收集换成两颗小核来发，步时 6.518 和 6.517 秒，没变。右：小核队列 424 毫秒里排在前面的是谁：MoE 收集与散射 110（其中自己的链 76），"
               "挑 top-k 79（几乎全是自己的链），dKV 散射 56（自己的链 30），专家权重收集 43，注意力权重收集 35，数据格式转换 33，专家梯度规约 29，其余 38。")
    y0 = f.header("剩下属于通信的露出：大的贴着链路上限，排队多半排在自己人后面",
                  "左：每颗芯片要收的字节换成时间，浅色是链路上限给的理论区间、深色是实测最短（毫秒）；右：小核队列 424 毫秒里，排在前面的是谁",
                  [(LBL, "理论（链路上限）"), (BL, "实测最短"), (OR, "排在别人后面"), (RD, "排在同类自己的链后面")])
    PH = 340
    LW = 660
    py = f.panel(0, y0, LW, PH, "Ⓐ 贴着芯片间链路的上限", BL)
    X0, SC = 250, 78.0
    for i, (lab, gb, lo, hi, m) in enumerate(L):
        yy = py + 40 + i * 64
        f.t(X0 - 14, yy + 14, lab, INK, True, 14, "end")
        f.t(X0 - 14, yy + 34, "%.2f GB／芯片" % gb, GY, False, 12, "end")
        f.box(X0 + lo * SC, yy + 2, (hi - lo) * SC, 18, LBL, LBL, 2)
        f.box(X0, yy + 2, lo * SC, 18, "#e8f0fe", "#e8f0fe", 2)
        f.box(X0, yy + 24, m * SC, 16, BL, BL, 2)
        f.t(X0 + m * SC + 8, yy + 38, "%.2f" % m, BL, True, 13.5)
        f.t(X0 + hi * SC + 8, yy + 17, "%.1f–%.1f" % (lo, hi), GY, False, 12.5)
    f.t(X0, py + PH - 44, "换成两颗小核来发：%.3f → %.3f 秒，没变" % D.DUAL_SC, GY, True, 13)
    f._pan = None
    RX = LW + 30
    RWd = W - RX
    py2 = f.panel(RX, y0, RWd, PH, "Ⓑ 小核队列 424 毫秒：排在谁后面", OR)
    X1, SC2 = RX + 200, 3.2
    for i, (lab, v, own) in enumerate(Q):
        yy = py2 + 36 + i * 34
        f.t(X1 - 12, yy + 17, lab, INK, False, 13.5, "end")
        if own is None:
            f.box(X1, yy + 3, v * SC2, 20, RD, RD, 2)
            f.t(X1 + v * SC2 + 8, yy + 18, "%d（几乎全是自己的链）" % round(v), RD, True, 13)
        else:
            f.box(X1, yy + 3, own * SC2, 20, RD, RD, 2)
            f.box(X1 + own * SC2, yy + 3, (v - own) * SC2, 20, OR, OR, 2)
            f.t(X1 + v * SC2 + 8, yy + 18, ("%d（自己的链 %d）" % (round(v), round(own))) if own else "%d" % round(v), RD if own else OR, bool(own), 13)
    f._pan = None
    yb = f.band(y0 + PH + 20, "warn", "链路满了，换几颗小核来发都一样，只能少搬字节或换位置；排在自己人后面是吞吐问题，换次序帮不上，要拆成流水或让每一环变短", [])
    yb = f.src(yb + 10,
               "实测：同作业 profile 中位步；「实测最短」是同一条集合通信在一步里最短的那一次（当作纯传输）。权重收集改两颗小核：同作业 24 步逐位，被等的那条执行时间不变（3.91 对 3.92 毫秒）。"
               "右图按每一次排队时排在前面的操作归类；「自己的链」指同类操作前后依赖、和主核计算交替的一串（MoE：收集 → 矩阵乘 → 收集；top-k：一块接一块）。",
               "官方公布 v7x 每条芯片间链路双向 200 GB/s、每芯片 6 条，64 片及以上的切片由一个或多个 4×4×4 立方体组成、按三维环面互连（64 片正好一个）；单向按一半 100 算（本课推导），可达效率按九成到满算（推断），收入上限取 540–600 GB/s。"
               "推断（未查实现）：一颗芯片从外面收整张张量的 126/128，片内两个设备共享，否则实测时间对不上；官方原话是两块晶粒之间的连接比一条一维芯片间链路（1D ICI link）快 6 倍，片内转发不成瓶颈。一步里集合通信的纯传输合计约 1.2 秒、只占步时约两成：总量不是瓶颈，问题在位置。参数切在全部 128 个设备上，最大那条收集是 128 路、64 片全上，三个轴的 6 条链路都用上；第六节那条链只走两个轴。实测：后来在接近最重的那颗上量，两个开关接回前 0.66 秒，接回后约 0.61 秒，落在推断区间的下沿。")
    f.save("fig8b-dsa-link.svg", yb + 14)


def fig_window():
    S = D.SWIN
    f = Fig(W, "S 层反向一层分三段：头 30.5 毫秒（重收本层的专家权重，小核 0 忙 60%），中 28.8 毫秒（MoE 反向和重算，小核 0 只忙 32%，约 19 毫秒空着），"
               "尾 30.2 毫秒（注意力反向、dKV 散射、梯度规约，小核 0 忙 76%）。下一层要重收的专家权重 wi 4 毫秒、wo 2 毫秒，放进中段放得下；"
               "以前试过的跨层预取是在层的开头或尾部发，挤掉了自己的散射和规约，所以没快。这次放进中段：收集的露出少了 66 毫秒，主核计算却多了 175 毫秒，三种放法上卡都慢 137 到 307 毫秒，不采用。下面两行整步的主核时间：不预取是计算 4797 加露出 130.3 毫秒；预取放中段，露出短到 64.2，计算却多出 175 毫秒（红斜纹），终点竖线更靠右。")
    a_exp, b_exp = D.PREFETCH_EXPOSED
    a_tc, b_tc = D.PREFETCH_TC
    assert round(a_exp - b_exp) == 66 and b_tc - a_tc == 175
    y0 = f.header("中段空着，预取放进去反而更慢",
                  "上：一层 S 层反向的三段（横向按时长画），细条 ＝ 这一段里小核 0 在忙的比例；下：整步的主核时间，不预取 vs 预取放中段（另一把横轴，条从 4600 毫秒画起）",
                  [(PU, "小核 0 忙的比例"), (GR, "下一层要重收的专家权重（6 毫秒）"), (BL, "主核计算"), (RD, "露出：主核在等收集")])
    PH = 250
    py = f.panel(0, y0, W, PH, "一层 S 层反向（rank 0 口径，扫描组内 16 层平均）", PU)
    X0, SC = 80, (W - 160) / 89.5
    x = X0
    for i, (lab, ms, busy) in enumerate(S):
        w = ms * SC
        f.box(x, py + 56, w, 50, "#fef7e0" if i != 1 else "#e6f4ea", LINE, 3)
        f.t(x + w / 2.0, py + 44, lab, INK, True, 13.5, "middle")
        f.t(x + w - 12, py + 87, "%.1f 毫秒" % ms, GY, True, 14, "end")
        f.box(x + 10, py + 120, w - 20, 14, LINE2, LINE2, 7)
        f.box(x + 10, py + 120, (w - 20) * busy / 100.0, 14, PU, PU, 7)
        f.t(x + w / 2.0, py + 156, "小核 0 忙 %d%%" % busy, PU, True, 14, "middle")
        x += w + 2
    xm = X0 + S[0][1] * SC + 2 + 24
    gw = sum(D.NEXT_AG_MS) * SC
    f.box(xm, py + 62, gw, 38, GR, GR, 3)
    f.t(xm + gw + 10, py + 87, "下一层的 wi 4 ＋ wo 2", GR, True, 13)
    f.t(X0, py + 196, "以前的预取发在头、尾两段：挤掉本层自己的重收、dKV 散射和梯度规约，所以没快", RD, False, 13.5)
    f._pan = None
    # 下：主核整步时间（不预取 vs 预取放中段），把失败画出来
    f.p.append('<defs><pattern id="hatchR" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
               '<rect width="7" height="7" fill="#fce8e6"/><line x1="0" y1="0" x2="0" y2="7" stroke="#d93025" stroke-width="3"/></pattern></defs>')
    PH2 = 204
    y2 = y0 + PH + 18
    py2 = f.panel(0, y2, W, PH2, "整步的主核：只画主核计算 ＋ 这一项收集的露出（毫秒）", BL)
    B0, S2, XA = 4600.0, 1.75, 300
    rows = (("不预取", a_tc, 0, a_exp), ("预取放中段", a_tc, b_tc - a_tc, b_exp))
    for i, (lab, tc, extra, ex) in enumerate(rows):
        yy = py2 + 30 + i * 64
        f.t(XA - 14, yy + 25, lab, INK, True, 15, "end")
        f.box(XA, yy + 6, (tc - B0) * S2, 30, BL, BL, 3)
        if extra:
            f.box(XA + (tc - B0) * S2, yy + 6, extra * S2, 30, "url(#hatchR)", RD, 2, sw=1.6)
        x_ex = XA + (tc + extra - B0) * S2
        f.box(x_ex, yy + 6, ex * S2, 30, RD, RD, 2)
        xe = x_ex + ex * S2
        f.line(xe, yy - 2, xe, yy + 44, INK, 2.2, arrow=False)
        lab_r = ("露出 %.1f" % ex) if not extra else ("多算 %d（红斜纹）＋ 露出 %.1f（少 %d）" % (extra, ex, round(a_exp - b_exp)))
        f.t(xe + 12, yy + 26, lab_r, RD, True, 14)
    f.t(XA, py2 + 30 + 2 * 64 + 4, "竖线 ＝ 这两项加起来的终点：露出短了，计算长得更多，整体更靠右", GY, False, 13.5)
    f._pan = None
    PH = PH + 18 + PH2
    yb = f.band(py + PH + 20, "warn", "省下的通信落到了主核计算上，不采用：三种放法上卡都慢 137–307 毫秒", [])
    yb = f.src(yb + 10,
               "实测（rank 0 口径）：同作业 profile 里扫描组内 16 个 S 层反向的平均；段的边界按「上一层梯度规约完成 → 本层专家权重重收完成 → 第一个稀疏注意力反向核 → 本层梯度规约完成」切。",
               "后来在重的那颗上量（两个开关接回以后）：中段小核 0 忙 44%，每层空约 15 毫秒，下一层的 6 毫秒重收照样放得下；上图 rank 0 那组没开专家维切 FSDP，开了以后每层每颗小核约再空 4 毫秒（推断）；重的那颗上的 15 毫秒已经含这部分。"
               "结论那条（同作业，24 步，第 12–21 步中位，对照 5.917 秒）：三种放法比对照慢 137／225／225／307 毫秒；预取进循环体那一格带 profile（轻的那颗），S 层反向专家权重收集露出 130.3 → 64.2 毫秒，主核计算 4797 → 4972 毫秒；"
               "空包装 −3、只拆循环 −5 毫秒（都在噪声内），多出的计算来自预取的数据通路本身，具体是哪一项还没逐项钉。")
    f.save("fig8b-dsa-window.svg", yb + 14)


def fig_scale():
    S = D.SCALE
    f = Fig(W, "左：256K、每设备 16K token，FSDP 8 乘上下文并行 16，多出来的片数给数据并行：64 片一步 6.521 秒，128 片 7.401，256 片 6.934，512 片 6.976，1024 片 7.146 秒；"
               "1024 片弱扩展效率 91.3%，每秒约 470 万 token。右：1M 长度在 64 片上：条长画显存，红线是上限 94.74 GiB。正式配置每设备 16K（跟 256K 每设备形状一样），一步 8.186 秒（10 步作业取第 2–6 步中位）、实机显存峰值 91.99 GiB；"
               "稠密 1M 在较早的代码上离线编译就放不下（121.6 和 133.7 GiB），画成越过红线的虚框。1M 的读数全部是合成挑选。")
    assert abs(D.M1_FORMAL[1] - 8.19) < 0.005                    # 标题的 8.19 秒＝面板 8.186（合成挑选）
    y0 = f.header("放大：256K 到 1024 片还剩 91.3%；1M 正式配置 64 片一步 8.19 秒（合成挑选）",
                  "左：片数翻倍、每设备的活不变，一步多少秒（越平越好）；右：1M 长度每设备要多少显存，红线是显存上限",
                  [(BL, "256K 一步：算弱扩展的两端"), (LBL, "256K 一步：中间规模"), (CY, "1M 显存"), (RD, "稠密放不下")])   # R15：说明深浅蓝
    PH = 330
    LW = 780
    py = f.panel(0, y0, LW, PH, "Ⓐ 256K：每设备的活不变，片数从 64 到 1024", BL)
    ax0, ax1 = 110, LW - 60
    base = py + 270
    SCy = 26.0
    bw = 70
    for i, (n, s) in enumerate(S):
        xc = ax0 + i * (ax1 - ax0) / 4.0
        h = s * SCy
        f.box(xc - bw / 2.0, base - h, bw, h, BL if i in (0, 4) else LBL, BL if i in (0, 4) else LBL, 3)
        f.t(xc, base - h - 10, "%.3f" % s, BL, True, 14, "middle")
        f.t(xc, base + 24, "%d 片" % n, INK, True, 14, "middle")
    f.line(ax0 - 50, base - S[0][1] * SCy, ax1 + 30, base - S[0][1] * SCy, GY, 1.2, dash="5,4", arrow=False)
    f.t(ax0 - 40, py + 22, "1024 片：弱扩展 %.1f%%（64 片一步 ÷ 1024 片一步）" % D.WEAK_EFF, BL, True, 15)
    f.t(ax0 - 40, py + 44, "每秒约 470 万 token", GY, False, 13)
    f._pan = None
    RX = LW + 30
    RWd = W - RX
    py2 = f.panel(RX, y0, RWd, PH, "Ⓑ 1M（1,048,576）：64 片", CY)
    X1 = RX + 30
    SCm = 4.0                                            # 像素／GiB：条长画显存，秒数作标签
    LIM = D.M1_MEM_LIMIT_GIB
    xl = X1 + LIM * SCm
    for i, (lab, s, gib) in enumerate((D.M1_FORMAL,)):
        yy = py2 + 60 + i * 80
        f.t(X1, yy, lab, INK, True, 14)
        f.box(X1, yy + 10, gib * SCm, 28, CY, CY, 3)
        f.t(X1 + gib * SCm - 8, yy + 29, "实机峰值 %.2f GiB" % gib, "#fff", True, 13.5, "end")
        f.t(X1, yy + 58, "一步 %.3f 秒，每芯片每秒 %s token（合成挑选）" % (s, format(D.M1_FORMAL_TOK, ",")), CY, False, 13)
    yy = py2 + 60 + 1 * 100
    lo_g, hi_g = D.M1_DENSE_GIB
    f.t(X1, yy, "稠密 1M 离线编译放不下（%.1f／%.1f GiB）" % D.M1_DENSE_GIB, RD, True, 14)
    f.box(X1, yy + 10, LIM * SCm, 28, "#fce8e6", RD, 3, sw=1.6, dash="5,3")
    f.box(xl, yy + 10, (lo_g - LIM) * SCm, 28, "#f6aea9", RD, 3, sw=1.6, dash="5,3")
    f.t(xl + (lo_g - LIM) * SCm / 2.0, yy + 29, "越过上限", RD, True, 13, "middle")
    f.line(xl, py2 + 30, xl, yy + 48, RD, 2, arrow=False)
    f.t(xl + 6, py2 + 22, "显存上限 %.2f GiB" % LIM, RD, True, 13)
    f._pan = None
    yb = f.band(y0 + PH + 20, "ok", "片数翻 16 倍一步只慢一成：弱扩展 %.1f%%；1M 正式配置实机峰值 %.2f GiB，在上限线内" % (D.WEAK_EFF, D.M1_FORMAL[2]), [])
    yb = f.src(yb + 10,
               "实测（第 12–21 步中位）：256K 这组用的是早于第十三节小核三刀的一版代码，回放真实挑选，不和 64 片第十三节的读数直接比；各规模跨运行复跑逐位（到 2048 个设备）。"
               "弱扩展效率 ＝ 64 片一步 ÷ 1024 片一步（本课推导）。新代码上 256／512 片 6.124／6.117 秒，对 64 片 5.847 秒（另一个作业）是 95.5%／95.6%；这两格还加了一项：优化器正交化不切数据并行轴（不加是 93.9%）；未画。",
               "1M：正式配置上下文并行 64 × FSDP 2，真实图文输入、合成挑选（真实挑选的 1M 还没有读数），同一产物复跑 10 次逐位，显存是实机峰值；旋转位置编码的长度只为测速度取值。"
               "稠密那两格是较早代码上两种切法的离线读数。")
    f.save("fig8b-dsa-scale.svg", yb + 14)


fig_camp()
fig_rank()
fig_link()
fig_window()
fig_scale()
