# -*- coding: utf-8 -*-
r"""专题九 · 第十二节「稀疏核进了整模型以后：排先后、守正确、调度的边界」的图（2026-11-28 补）。

fig8b-dsa-uni      回答：现在多快？—— 四个长度统一一套配置 0.95／1.19／1.62／2.35 倍（路由仍按浮点相等求导时 0.97／1.22／1.65／2.40）；
                   256K 从 2.18 到 2.35 每一格做了什么。
fig8b-dsa-order    回答：要让「第 k 块的收集不早于第 k−4 块的核」，怎么写才算数？—— 优化屏障被化简掉（同时 8 份暂存）；
                   空内核接成真实依赖（4 份）；缓冲轮转，槽本身就是依赖（2 份）。
fig8b-dsa-feq      回答：梯度为什么不能靠浮点相等找位置？—— max 的反向按「等于前向答案」给梯度；编译器重算出的那份末位不同，相等判假，梯度静默为 0；
                   按整数下标定位就没有这回事。
fig8b-dsa-fence    回答：异步写的 wait 等的是什么？—— 带加法的间接写，wait 只等源读完；下一笔写同一行、或紧接着读回，必须先等写落地（写栅栏）。
fig8b-dsa-flat     回答：扁平层结构为什么慢？—— 四层重算互不依赖，被一起提到反向最前面；补回层序拿回 0.53 秒，还差 0.17 秒。
fig8b-dsa-pot      回答：露出的通信为什么没被盖住？—— 前面的计算够（11–87 毫秒），只是没挪对；要挪就得在小核的先进先出队列里插到几十个操作前面。
fig8b-dsa-budget   回答：冲 3 倍还差什么？—— 主核计算 5.04 秒、两颗小核 3.81／3.20 秒；就算全部藏好也只到 5.04 秒，离 5.10 只剩约 60 毫秒。

⛔ 数字全部 import 自 topic08b_numbers.py（DSA_UNI_* 等），断言在那边。不写内部代码名、运行库版本、开关名、机器名、桶路径。
"""
import topic08_figfont  # noqa: F401
from topic03_draw import Fig, BL, OR, GR, RD, GY, INK, GY2, LINE, LINE2, PU
Fig.BAND_KEEP_LINES = 0
import topic08b_numbers as N

W = 1400
KS = ("32K", "64K", "128K", "256K")
LBL = "#a8c7fa"


def fig_uni():
    R, U, V = N.DSA_REAL_LEN_X, N.DSA_UNI_X, N.DSA_UNI_NOR_X
    f = Fig(W, "左：四个长度对稠密快几倍。第二轮之后（第十一节）是 0.83、1.08、1.46、2.18 倍；四个长度统一成一套配置以后是 0.97、1.22、1.65、2.40 倍；"
               "再把路由改成按整数下标求导（多约 0.1 秒，0.105–0.124）是 0.95、1.19、1.62、2.35 倍，这是第十二节那时的读数（之后的读数在第十三节）。"
               "右：256K 一步从 7.03 秒到 6.51 秒，每一格各自同作业对稠密：专家权重收集提前发并攒批统计量 6.81 秒，专家梯度跨卡规约改 BF16 6.50 秒，两项通信重叠 6.40 秒，"
               "四个长度统一一套 6.38 秒，路由按整数下标求导 6.51 秒。")
    y0 = f.header("四个长度一套：256K 2.35 倍，每个长度都比上一版快一截",
                  "左：对稠密快几倍，每个长度稠密与稀疏同一作业，每设备 16K 个 token；右：256K 每多做一件事后的一步（秒），右侧是对同作业稠密的倍数",
                  [(BL, "第二轮之后"), (GY2, "统一配置，路由按浮点相等"), (GR, "统一配置 ＋ 按下标求导")])   # R15：第二轮之后那组数在长度图里是深蓝，这里保持深蓝；新配置换绿
    PH = 400
    LW = 640
    py = f.panel(0, y0, LW, PH, "Ⓐ 四个长度，对稠密快几倍", BL)
    ax0, ax1 = 80, LW - 50
    ay0, ay1 = py + 320, py + 50
    Y = lambda v: ay0 - (v - 0.5) / 2.0 * (ay0 - ay1)
    X = lambda i: ax0 + 40 + i * (ax1 - ax0 - 40) / 3.0      # 第一个点离开纵轴刻度字
    for v in (0.5, 1.0, 1.5, 2.0, 2.5):
        f.line(ax0, Y(v), ax1, Y(v), LINE2 if v != 1.0 else GY, 1.4 if v == 1.0 else 1, dash="5,4" if v == 1.0 else None, arrow=False)
        f.t(ax0 - 10, Y(v) + 5, "%.1f×" % v, GY, False, 12.5, "end")
    for i, k in enumerate(KS):
        f.t(X(i), ay0 + 26, k, INK, True, 14, "middle")
    for col, D, dy in ((BL, R, 30), (GY2, V, -30), (GR, U, -12)):
        pts = [(X(i), Y(D[k])) for i, k in enumerate(KS)]
        f.path(pts, col, 3.0 if col == GR else 2.2, arrow=False)
        for i, (x, yv) in enumerate(pts):
            f.box(x - 5, yv - 5, 10, 10, col, col, 5)
            if col == GR and i == 3:                          # 256K 的绿数字放左上，免得跟灰线的 2.40 叠在一起
                f.t(x - 12, yv - 8, "%.2f" % D[KS[i]], GR, True, 13, "end")
            elif col != GY2 or i == 3:
                f.t(x + (16 if col == GY2 else 0), yv + dy + (18 if col == GY2 else 0), "%.2f" % D[KS[i]], GY if col == GY2 else col, True, 13, "start" if col == GY2 else "middle")
    f.t(ax1 - 4, Y(1.0) + 20, "打平", GY, True, 13, "end")
    f._pan = None
    RX = LW + 30
    RWd = W - RX
    py2 = f.panel(RX, y0, RWd, PH, "Ⓑ 256K：2.18 → 2.35 倍，每一格做了什么", GR)
    X0, SC = RX + 300, 52.0
    B0 = 5.0
    for i, (lab, s, d) in enumerate(N.DSA_UNI_PATH):
        yy = py2 + 22 + i * 52
        lab2 = lab.split("（")[0]
        f.t(X0 - 14, yy + 21, lab2, INK, True, 13.5, "end")
        col = GR if i == len(N.DSA_UNI_PATH) - 1 else (BL if i == 0 else GY2)
        f.box(X0, yy + 4, (s - B0) * SC, 26, col, col, 3)
        f.t(X0 + (s - B0) * SC + 10, yy + 22, "%.2f 秒　%.2f×" % (s, d / s), GR if i == len(N.DSA_UNI_PATH) - 1 else GY, True, 13.5)
    f.t(X0, py2 + PH - 52, "条从 5 秒画起；每一格的稠密 15.31–15.33 秒", GY, False, 12.5)
    f._pan = None
    yb = f.band(y0 + PH + 20, "ok", "四个长度一套配置都比各自原来的推荐快；为了正确性多付的那一刀（按下标求导）约 2%，倍数照写", [])
    yb = f.src(yb + 10,
               "实测（每个长度稠密与稀疏同一作业，第 12–21 步中位数）：64 片 v7x，上下文并行 2／4／8／16，每设备 16K 个 token，回放公开的 Hy4 预览版真实挑选，全层蒸馏、教师只在反向。"
               "按下标求导这一版：稠密 4.608／6.018／8.988／15.306 秒，稀疏 4.861／5.055／5.553／6.506 秒；路由仍按浮点相等求导那一批：稠密 4.600／6.019／8.976／15.310 秒，稀疏 4.752／4.936／5.432／6.381 秒。"
               "按下标求导的代价（同产物对比）＋105／＋124／＋121／＋123 毫秒。",
               "之后又加了写栅栏和前后向暂存两块轮转，同作业复测稠密 4.601／6.025／8.973／15.298 秒、稀疏 4.858／5.052／5.561／6.508 秒，倍数变化都在 0.01 以内。"
               "右图每一格各自同作业对稠密；专家梯度规约改 BF16 改了数值，四个种子各 300 步对照、偏差在判定线以内后采用。比 32K／64K／128K 原来的推荐快 0.24／0.15／0.19 秒（同一份新代码上比，不含按下标求导）。")
    f.save("fig8b-dsa-uni.svg", yb + 14)


def _lane(f, x0, y, n, w, gap, col, labs, h=24):
    for i in range(n):
        f.box(x0 + i * (w + gap), y, w, h, col, col, 3)
        f.t(x0 + i * (w + gap) + w / 2.0, y + 17, labs[i], "#fff", True, 12, "middle")


def fig_order():
    f = Fig(W, "反向把稀疏注意力拆成 8 块，每块先由小核把选中的 KV 行收进一块暂存，再跑反向核。要求第 k 块的收集不早于第 k−4 块的核，这样同时最多 4 份暂存。"
               "上：用优化屏障写，编译前几百个，最终程序里一个不剩；调度器把 8 块的收集一口气提到最前，同时 8 份暂存，编译峰值多 1.3 到 5.2 GiB，一个程序到 99.33 GiB 编不过。"
               "中：让收集的下标过一道空的 Pallas 内核，第 k−4 块的输出当它的第二个操作数，编译器看不穿，只能当真依赖；最终程序里一个不少，最多 4 份。"
               "下：暂存固定两块轮转，第 k 块的收集原地写进第 k−2 块的核交回来的那块缓冲；槽本身就是依赖，同时 2 份，不要空调用。")
    y0 = f.header("要排先后，用真实依赖：屏障会被化简掉；空内核顶得住；最好让缓冲自己轮转",
                  "反向 8 块（示意，块长不按比例）：上一条是小核在收集（G），下一条是主核在跑反向核（K）；右边数同时活着几份暂存",
                  [(PU, "小核：收集进暂存"), (BL, "主核：反向核"), (RD, "约束丢了")])
    rows = (("① 优化屏障", RD, "收集全提到最前：同时 8 份", "屏障在最终程序里 0 个；峰值 ＋1.3–5.2 GiB，有程序编不过"),
            ("② 空内核接依赖", OR, "第 k 块等第 k−4 块的核：最多 4 份", "最终一个不少；代价约 25 份 2.5 MB 的下标拷贝"),
            ("③ 缓冲轮转", GR, "槽本身就是依赖：同时 2 份", "空调用 85 → 25 个；0 拷贝；峰值 ±0.3 GiB，步时 ≤0.2%"))
    PH = 70 + 3 * 132
    py = f.panel(0, y0, W, PH, "三种写法，同一个约束", BL)
    X0, BW, GP = 210, 58, 6
    G = ["G%d" % (i + 1) for i in range(8)]
    K = ["K%d" % (i + 1) for i in range(8)]
    for r, (lab, col, head, tail) in enumerate(rows):
        yy = py + 40 + r * 132
        f.t(X0 - 16, yy + 30, lab, col, True, 15, "end")
        if r == 0:      # 全部收集挤在最前，核排在后面
            _lane(f, X0, yy, 8, BW, GP, PU, G)
            _lane(f, X0 + 3 * (BW + GP), yy + 32, 8, BW, GP, BL, K)
            f.box(X0 - 4, yy - 4, 8 * (BW + GP) + 4, 32, "none", RD, 4, sw=2, dash="5,3")
        else:
            lag = 4 if r == 1 else 2
            for i in range(8):
                gx = X0 + i * (BW + GP)
                f.box(gx, yy, BW, 24, PU, PU, 3)
                f.t(gx + BW / 2.0, yy + 17, G[i], "#fff", True, 12, "middle")
                kx = gx + (BW + GP)
                f.box(kx, yy + 32, BW, 24, BL, BL, 3)
                f.t(kx + BW / 2.0, yy + 49, K[i], "#fff", True, 12, "middle")
                if i in (lag, 7):          # 只画两条示例依赖：第 k 块的收集 ← 第 k−lag 块的核；竖线走 K 块之间的缝
                    px = X0 + (i - lag + 1) * (BW + GP) + BW / 2.0
                    gap = X0 + i * (BW + GP) + BW + GP / 2.0
                    yl = yy + 66 + (6 if i == 7 else 0)
                    f.path([(px, yy + 56), (px, yl), (gap, yl), (gap, yy + 27)], col, 1.6, dash="4,3")
                    f.t(gap + 6, yl + 4, "G%d 等 K%d" % (i + 1, i - lag + 1), col, True, 11.5)
        TX = X0 + 11 * (BW + GP) + 20
        f.t(TX, yy + 18, head, col, True, 15)
        f.t(TX, yy + 46, tail, GY, False, 13)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "优先级：先让数据本身带依赖（缓冲轮转、输出原地交给下一步）；做不到用空内核；优化屏障不拿来排先后", [])
    yb = f.src(yb + 10,
               "实测（反向逐块重收集，在途上限 4 块）：优化屏障编译前 349–404 个，最终 HLO 里 0 个、也没留下控制依赖；若干循环体里调度器把所有块的重收集提到最前，反向 4–20 处违规、前向 20 处，"
               "暂存同时存活 4 → 8 份；编译峰值高 1.3–5.2 GiB，一个 32K 程序 89.59 → 99.33 GiB（上限 94.74）编不过。",
               "空内核：输入原地别名成输出、核体为空，前一块的一个元素作第二个操作数；32K 程序最终 HLO 里 115 个全在、0 违规；整模型步时差 −0.51% 到 ＋0.47%，24 步逐位。"
               "缓冲轮转：第 n 块的收集原地写进第 n−2 块的核交回的缓冲；256K 程序里空调用 85 → 55（反向）→ 25（前向也轮转）个，剩下的是另一路；同时 2 份、0 拷贝、0 违规。"
               "坑：Pallas 只把核里有写效应的 ref 变成别名输出，只读的 ref 交回去就是输入本身，没有依赖。")
    f.save("fig8b-dsa-order.svg", yb + 14)


def fig_feq():
    D = N.DSA_FEQ_DEMO
    f = Fig(W, "左：JAX 对 max 求导，梯度给「等于前向答案」的位置，并列就平分。输入 1、3、3 得 0、0.5、0.5；把第三个数减 1 个 ulp，得 0、1、0。"
               "中：路由权重用 max(where(onehot, 分数, −∞)) 取值，前向答案来自原来那份分数；反向比较时用的分数，如果是编译器在显存紧张时重算出来的那一份，末位可能不同，相等判假，这个槽位的梯度被选成 0，没有 NaN、没有报错。"
               "右：按整数下标定位，梯度 ＝ 各槽位的梯度乘「下标等于这个专家」，跟分数的末位无关。")
    y0 = f.header("梯度别靠浮点相等找位置：重算出来的那份末位不同，梯度静默为 0",
                  "以 MoE 路由取 top-k 权重为例：前向知道「这一槽是第几个专家」，max 之后编号丢了，反向只能靠「值还相等」找回来",
                  [(BL, "原来那份"), (OR, "重算的那份"), (RD, "梯度丢了"), (GR, "按下标")])
    PH = 330
    W1, W2 = 360, 560
    py = f.panel(0, y0, W1, PH, "Ⓐ max 的导数看的是值", BL)
    for i, (x, g) in enumerate(((("1", "3", "3"), ("0", "0.5", "0.5")), (("1", "3", "3−1ulp"), ("0", "1", "0")))):
        yy = py + 56 + i * 130
        f.t(24, yy, "输入", GY, True, 13)
        f.t(24, yy + 54, "梯度", GY, True, 13)
        for j in range(3):
            f.box(80 + j * 88, yy - 20, 80, 30, "#fff", BL, 4, sw=1.4)
            f.t(80 + j * 88 + 40, yy + 1, x[j], BL, True, 13.5 if j < 2 or i == 0 else 12, "middle")
            gc = GR if g[j] != "0" else GY
            f.box(80 + j * 88, yy + 34, 80, 30, "#fff", gc, 4, sw=1.4)
            f.t(80 + j * 88 + 40, yy + 55, g[j], gc, True, 13.5, "middle")
    f.t(24, py + PH - 44, "差 1 个 ulp，就一点不给", RD, True, 14)
    f._pan = None
    RX = W1 + 24
    py2 = f.panel(RX, y0, W2, PH, "Ⓑ 前向答案读原来那份，反向比较读重算那份", RD)
    rows = (("前向", "where(onehot, s, −∞)", "max ＝ 0.60", BL),
            ("反向比较", "where(onehot, s′, −∞)", "s′ ≠ 0.60（多 1 ulp）", OR),
            ("结果", "这一槽的梯度", "选成 0（不是 NaN）", RD))
    for i, (a, b, c, col) in enumerate(rows):
        yy = py2 + 50 + i * 82
        f.t(RX + 22, yy + 22, a, col, True, 14.5)
        f.box(RX + 120, yy, 220, 34, "#fff", col, 5, sw=1.4)
        f.t(RX + 230, yy + 22, b, col, True, 12.5, "middle", mono=True)
        f.line(RX + 344, yy + 17, RX + 372, yy + 17, col, 1.6)
        f.t(RX + 380, yy + 22, c, col, True, 13.5)
    f.t(RX + 22, py2 + PH - 44, "s′ 来自编译器重算的那颗融合：切块不同，累加顺序不同", GY, False, 13)
    f._pan = None
    RX2 = RX + W2 + 24
    W3 = W - RX2
    py3 = f.panel(RX2, y0, W3, PH, "Ⓒ 按整数下标定位", GR)
    f.t(RX2 + 20, py3 + 50, "前向：按下标取分数", INK, True, 14)
    f.t(RX2 + 20, py3 + 90, "反向：Σk gk · [idxk ＝ e]", GR, True, 14, mono=True)
    f.t(RX2 + 20, py3 + 130, "只比整数，跟末位无关", GR, True, 14)
    f.t(RX2 + 20, py3 + 182, "演示：%d 个 token × %d 个专家 × k ＝ %d" % D[:3], GY, False, 13)
    f.t(RX2 + 20, py3 + 208, "把 %d 个槽位的重算值挪 1 ulp：" % D[3], GY, False, 13)
    f.t(RX2 + 20, py3 + 236, "相等定位 → 这些槽位全为 0", RD, True, 13.5)
    f.t(RX2 + 20, py3 + 262, "按下标 → 逐位不变", GR, True, 13.5)
    f._pan = None
    yb = f.band(py + PH + 20, "warn", "凡是「前向结果 == 反向重算值」的浮点比较（max、min、clip）都不安全；用整数下标，再扫最终程序里的浮点相等掩码", [])
    yb = f.src(yb + 10,
               "JAX（0.11／0.12）里 reduce_max 的导数规则：位置指示 ＝ operand ＝＝ 前向答案，梯度按并列个数平分（CPU 实测 [1,3,3] → [0,0.5,0.5]，[1,3,3−1ulp] → [0,1,0]）。"
               "编译器在显存紧张时会把一颗融合重算一份（名字带 .remat），融合体和切块可以不同，末位就可能不同；计数那颗融合若读原值，比较失败处被 select 选成 0，所以静默。",
               "演示（纯 JAX，CPU）：照最终程序里那两颗融合的结构写出 max 的反向，计数读原分数、散回读「重算的那份」；随机挑 5% 的 (token, k) 槽位，把重算值往上挪 1 ulp，这 1517 个槽位的梯度全部变成 0，其余逐位不变，没有 NaN。"
               "按整数下标的反向（Σk gk·[idxk＝e]）在同样的扰动下逐位不变。整模型上换成按下标，每步多约 0.1 秒（0.105–0.124，约 2%），前向融合跟着变，要重定基线。")
    f.save("fig8b-dsa-feq.svg", yb + 14)


def fig_fence():
    S = N.DSA_FENCE_STALE
    f = Fig(W, "小核把一块部分梯度用带加法的间接写，加进小核共享 VMEM（SPMEM，各子核共用；专题二的叫法）里同一批 key 的行。每笔写分两段：先读源，再把数加进目的地。wait 只等源读完就返回。"
               "上：不加栅栏，下一块对同一行的加法可能先落地，两笔加法先后颠倒，末位不同；最后一块加完紧接着把结果拷回，拷回可能读到还没加上的旧值。"
               "下：每块排空后发一次很小的本地拷贝，并等它写完；这种写等待会把之前发出的所有写一起围住，下一块和拷回都在加法落地之后。"
               "单卡微基准：不加栅栏 75 次里有 3732 个元素读到旧值，加了 0 个。整模型每步多 3 到 6 毫秒。")
    y0 = f.header("异步写要等写完：wait 等的是读，不是写",
                  "一个小核子核、同一行 key 的时间线（示意）：浅色 ＝ 读源，深色 ＝ 加进目的地；虚线 ＝ wait 返回的时刻",
                  [("#c6dafc", "读源"), (BL, "写进目的地（块 b）"), (PU, "写进目的地（块 b＋1）"), (OR, "拷回"), (GR, "写栅栏")])
    PH = 2 * 150 + 50
    py = f.panel(0, y0, W, PH, "两种写法", BL)
    X0, U = 250, 46.0
    for r, (lab, col) in enumerate((("不加栅栏", RD), ("加写栅栏", GR))):
        yy = py + 46 + r * 150
        f.t(X0 - 16, yy + 40, lab, col, True, 15.5, "end")
        # 块 b：读 0–2，写 2–5（写落地晚）
        f.box(X0, yy, 2 * U, 24, "#c6dafc", "#c6dafc", 3)
        f.t(X0 + U, yy + 17, "读源", BL, True, 12, "middle")
        wb_end = 6.0 if r == 0 else 4.0
        f.box(X0 + 2 * U, yy, (wb_end - 2) * U, 24, BL, BL, 3)
        f.t(X0 + 3.0 * U, yy + 17, "块 b 加进去", "#fff", True, 12, "middle")
        f.line(X0 + 2 * U, yy - 12, X0 + 2 * U, yy + 92, GY, 1.4, dash="4,3", arrow=False)
        f.t(X0 + 2 * U + 6, yy - 14, "wait 返回", GY, True, 12)
        if r == 0:
            f.box(X0 + 2.4 * U, yy + 32, 1.6 * U, 24, "#e9d2fd", "#e9d2fd", 3)
            f.box(X0 + 4.0 * U, yy + 32, 1.4 * U, 24, PU, PU, 3)
            f.t(X0 + 4.7 * U, yy + 49, "块 b＋1", "#fff", True, 12, "middle")
            f.box(X0 + 6.2 * U, yy + 64, 2.0 * U, 24, OR, OR, 3)
            f.t(X0 + 7.2 * U, yy + 81, "拷回", "#fff", True, 12, "middle")
            f.box(X0 + 3.95 * U, yy - 4, 2.1 * U, 64, "none", RD, 4, sw=2, dash="5,3")
            f.t(X0 + 9.0 * U, yy + 20, "块 b＋1 先于块 b 落地：两笔加法先后颠倒，末位不同", RD, True, 14)
            f.t(X0 + 9.0 * U, yy + 50, "拷回只等了读：可能读到还没加上的旧值", RD, True, 14)
            f.t(X0 + 9.0 * U, yy + 80, "微基准：%d 次，%d 个元素读回旧值" % S, RD, False, 13.5)
        else:
            f.box(X0 + 4.0 * U, yy, 0.8 * U, 24, GR, GR, 3)
            f.t(X0 + 4.4 * U, yy + 17, "栅栏", "#fff", True, 12, "middle")
            f.box(X0 + 4.8 * U, yy + 32, 1.6 * U, 24, "#e9d2fd", "#e9d2fd", 3)
            f.box(X0 + 6.4 * U, yy + 32, 1.6 * U, 24, PU, PU, 3)
            f.t(X0 + 7.2 * U, yy + 49, "块 b＋1", "#fff", True, 12, "middle")
            f.box(X0 + 8.2 * U, yy + 64, 1.6 * U, 24, OR, OR, 3)
            f.t(X0 + 9.0 * U, yy + 81, "拷回", "#fff", True, 12, "middle")
            f.t(X0 + 10.6 * U, yy + 20, "排空后发一次 4 KiB 本地拷贝，等它写完", GR, True, 14)
            f.t(X0 + 10.6 * U, yy + 50, "写等待连同之前发出的写一起等完", GR, True, 14)
            f.t(X0 + 10.6 * U, yy + 80, "单卡微基准 0 个；整模型每步 ＋%d–%d 毫秒" % N.DSA_FENCE_COST_MS, GR, False, 13.5)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "每对 start／wait 问清等的是哪一段；同一地址写完还要读或再写，先等写落地", [])
    yb = f.src(yb + 10,
               "JAX 的小核降级（lowering）代码里写明：间接散射只有一个信号量，跟踪本地的源，wait 只等读。这颗核每个查询块的加法排空后就开始下一块，最后再把小核共享 VMEM拷回 HBM，这两处都只靠时序。",
               "证据：单卡微基准（每个子核对同一 key 发两笔加法）不加栅栏 75 次 3732 个元素读到旧值，加栅栏 0 个；换一种把同一 key 的加法挤得更密的散射写法当正对照，不加栅栏 10/10 份第 0 步就和基线不同，加了 8/8 份 24 步逐位。"
               "长跑：栅栏版 7148 运行步、按程序顺序累加的向量后备 8670 运行步，都没出现过复跑不逐位。代价：整模型每步 ＋3–6 毫秒（约 0.1%，在同程序两格之间 5–10 毫秒的噪声里）。定案靠的是微基准和正对照，不靠堆步数：同一批里没修的现行版 5215 步也是 0 次分叉（专题八第十节），长跑只说明没出新问题。GPU 上同一个坑：TMA 批量写或批量规约用 wait_group.read 等，只等源读完，写没落地（PTX ISA 文档）。写栅栏的代价：约 0.1%，另一作业量到 0.17%。")
    f.save("fig8b-dsa-fence.svg", yb + 14)


def fig_flat():
    f = Fig(W, "一组 1 个 F 层加 3 个 S 层。上：嵌套循环，内层每一趟只有一层，天然是重算一层、反向一层。中：扁平写成一段循环体，四层的重算前向彼此没有依赖，"
               "编译器把它们连同重算要的权重收集一起提到反向最前面：激活和收好的权重同时活着（离线峰值 79.7 → 87.5 GiB），小核队列被一次发出的四层收集堵住，256K 慢 0.83 秒。"
               "下：给每层的重算接一个依赖，等后一层反向做完才开始，层序恢复，拿回 0.53 秒；最好的写法是只约束激活，6.67 秒，比同作业的嵌套 6.50 秒慢 0.17 秒。")
    y0 = f.header("扁平层结构：四层重算挤在反向最前面；补回层序拿回 0.53 秒",
                  "一组 4 层的反向（示意，块长不按比例）：R ＝ 重算前向，B ＝ 反向；上一条主核，下一条小核上的权重收集",
                  [(OR, "重算前向"), (BL, "反向"), (PU, "小核：权重收集"), (RD, "主核在等")])
    rows = (("嵌套（现行）", GR, "一层重算、一层反向", "256K 6.51 秒"),
            ("扁平", RD, "四层重算一起提前，收集堵在队头", "6.61 → 7.44 秒（两边都不带调优，＋0.83）"),
            ("扁平 ＋ 层序", OR, "重算等后一层反向做完", "7.26 → 6.73 秒（－0.53）；只约束激活最好：6.67 对同作业嵌套 6.50，慢 0.17"))
    PH = 50 + 3 * 120
    py = f.panel(0, y0, W, PH, "一组四层的反向", BL)
    X0, U = 200, 38.0
    L = ("S2", "S1", "S0", "F")
    for r, (lab, col, head, tail) in enumerate(rows):
        yy = py + 40 + r * 120
        f.t(X0 - 16, yy + 28, lab, col, True, 15, "end")
        x = X0
        if r == 1:
            for i, l in enumerate(L):
                f.box(X0 + i * 1.6 * U, yy + 34, 1.5 * U, 22, PU, PU, 3)
                f.t(X0 + i * 1.6 * U + 0.75 * U, yy + 50, l, "#fff", True, 11.5, "middle")
            f.box(X0, yy, 1.4 * U, 26, RD, RD, 3)
            x = X0 + 1.4 * U
            for l in L:
                f.box(x, yy, 1.0 * U, 26, OR, OR, 3)
                f.t(x + 0.5 * U, yy + 18, "R" + l[-1] if l != "F" else "RF", "#fff", True, 11.5, "middle")
                x += 1.0 * U
            for l in L:
                f.box(x, yy, 1.6 * U, 26, BL, BL, 3)
                f.t(x + 0.8 * U, yy + 18, "B" + (l[-1] if l != "F" else "F"), "#fff", True, 11.5, "middle")
                x += 1.6 * U + (0.4 * U if l != "F" else 0)
                if l != "F":
                    f.box(x - 0.4 * U, yy, 0.4 * U, 26, RD, RD, 2)
        else:
            for i, l in enumerate(L):
                f.box(x, yy + 34, 0.9 * U, 22, PU, PU, 3)
                f.t(x + 0.45 * U, yy + 50, l, "#fff", True, 11, "middle")
                f.box(x, yy, 1.0 * U, 26, OR, OR, 3)
                f.t(x + 0.5 * U, yy + 18, "R" + (l[-1] if l != "F" else "F"), "#fff", True, 11.5, "middle")
                x += 1.0 * U
                f.box(x, yy, 1.6 * U, 26, BL, BL, 3)
                f.t(x + 0.8 * U, yy + 18, "B" + (l[-1] if l != "F" else "F"), "#fff", True, 11.5, "middle")
                x += 1.6 * U
                if r == 2 and i < 3:
                    f.box(x, yy, 0.1 * U, 26, RD, RD, 1)
                    x += 0.1 * U
        TX = X0 + 14.2 * U
        f.t(TX, yy + 18, head, col, True, 15)
        f.t(TX, yy + 46, tail, GY, False, 13.5)
    f._pan = None
    yb = f.band(py + PH + 20, "warn", "「只多占显存、不该更慢」在不带调优时就不成立：循环边界替你排了层序；去掉它，就得用真实依赖把层序补回来", [])
    yb = f.src(yb + 10,
               "实测（256K，同作业，第 12–21 步中位）：两边都不带手工调优，嵌套 6.612、扁平 7.442 秒；两边全套调优，嵌套 6.514、扁平 7.263 秒；扁平加层序约束 6.733 秒（拿回 0.53）；"
               "只约束激活、不约束权重 6.669／6.671 秒（同作业嵌套 6.502），比全约束还快约 30 毫秒。32K／64K／128K 同样写法慢 0.19／0.17／0.22 秒。",
               "机理：最终 HLO 里四层重算的专家权重收集全在反向循环体最前面，层序约束后依次是 S2 → S1 → S0 → F，每条只比用的地方早一层。依赖用空内核接（屏障在调度前就被展开，无效）。"
               "剩下的 0.17 秒：F 层散射等待 ＋110、注意力权重重收 ＋170 毫秒，两条专家梯度规约互相挪等待，收好的专家权重在反向里多一次换布局拷贝。扁平留在实验分支，没进推荐配置。")
    f.save("fig8b-dsa-flat.svg", yb + 14)


def fig_pot():
    P = N.DSA_POT
    f = Fig(W, "露出最多的六条通信。灰条是现在它从发起到被用之间盖住的主核计算，只有 0.1 到 10.6 毫秒；浅蓝条是从最早能合法发起到被用之间的主核计算，"
               "多数有 15 到 87 毫秒，远大于它在小核上要执行的几毫秒，前面的计算够，只是没挪对。例外是 S 层专家权重的反向重收，迭代里前面只有 3.4 毫秒，要跨层才能提前。"
               "右边每行一根分段条，是这一段里小核上排着的活（行收集、散射、数据格式、权重收集各几个）：要提前发，就得在小核的先进先出队列里插到这几十个操作前面。")
    y0 = f.header("调度的边界：前面的计算够，只是没挪对；要挪，就得在小核队列里插队",
                  "每行一条露出的通信（256K，一步里平均到每条）；条 ＝ 主核计算的毫秒数",
                  [(GY2, "现在：发起 → 用之间的计算"), ("#c6dafc", "最早合法发起 → 用之间的计算"), (PU, "它在小核上要执行多久")])
    PH = 66 + 66 * len(P)
    py = f.panel(0, y0, W, PH, "六条露出最多的通信", BL)
    X0, SC = 300, 6.0
    QX, QS = X0 + 720, 2.3                                   # 右栏：每个排队的活 2.3 像素
    QCOL = {"行收集": GR, "散射": OR, "数据格式": GY2, "权重收集": BL}
    f.t(QX, py + 22, "要插到前面的小核活（个数）：", GY, True, 12.5)
    xl = QX
    for name in ("行收集", "散射", "数据格式", "权重收集"):
        f.box(xl, py + 30, 10, 10, QCOL[name], QCOL[name], 2)
        f.t(xl + 14, py + 39, name, GY, False, 11.5)
        xl += 14 + len(name) * 12 + 12
    for i, (lab, wait, sc, now, best, who) in enumerate(P):
        yy = py + 58 + i * 66
        f.t(X0 - 14, yy + 22, lab, INK, True, 13.5, "end")
        f.box(X0, yy + 2, best * SC, 18, "#c6dafc", "#c6dafc", 3)
        f.box(X0, yy + 2, max(now * SC, 2), 18, GY2, GY2, 3)
        f.t(X0 + best * SC + 8, yy + 16, "%.1f／%.1f 毫秒" % (now, best), BL, True, 12.5)
        if sc:
            f.box(X0, yy + 24, sc * SC, 10, PU, PU, 2)
            f.t(X0 + sc * SC + 6, yy + 34, "%.1f" % sc, PU, True, 11.5)
        else:
            f.t(X0, yy + 36, "没有紫条：小包，等的是对端", PU, False, 11.5)
        # 右栏：小核队列里排在它前面的活，画成一根分段条（长 ＝ 个数）
        segs = [(w.rsplit(" ", 1)[0], int(w.rsplit(" ", 1)[1])) for w in who.split("、")] if best >= 10 else []
        if segs:
            xq = QX
            for name, n in segs:
                c = QCOL[name]
                f.box(xq, yy + 4, n * QS, 22, c, c, 2)
                if n * QS > 34:
                    f.t(xq + n * QS / 2.0, yy + 20, "%d" % n, "#fff", True, 11.5, "middle")
                xq += n * QS
        else:
            f.t(QX, yy + 22, who, RD, True, 13)
    f._pan = None
    yb = f.band(py + PH + 20, "warn", "窗口和小核队列的先后是同一件事：调度器把发起放在用之前一两个核；提前就得越过一串收集、散射、数据格式，被越过的若在关键路径上，等待只是换了地方", [])
    yb = f.src(yb + 10,
               "实测（256K，同作业 profile 中位步）：最终程序的调度序 × profile 里每条指令实测的主核时长；「最早合法发起」＝ 它的输入里最后一个不是循环输入纯函数的生产者之后。"
               "每条等待（毫秒）：S 层专家梯度规约 5.26、F 层注意力投影权重重收 8.06、F 层专家梯度规约 3.14、F 层专家权重收集 3.25、S 层专家权重收集 1.89、S 层专家权重重收 4.02。",
               "S 层专家梯度规约那一段里两颗小核忙 99%／92%：小核满了，换位只是把等待在几条之间挪。")
    f.save("fig8b-dsa-pot.svg", yb + 14)


def fig_budget():
    B = N.DSA_BUD
    f = Fig(W, "256K 冲 3 倍的预算，毫秒。目标 5100（稠密 15.31 秒除以 3）。现在一步 6451：主核计算 5044，主核等 1355，空闲约 50。"
               "两颗小核各自的工作量 3811 和 3200。就算把小核的活和全部等待完美藏进主核计算，下限也是三者最大值 5044，离目标只剩约 60；"
               "再加上小核的活不能离开所在的层段，下限 5228，已经超过目标。主核计算 5044 里，稀疏注意力的主核核 1796，逐元素 1126，换布局与拷贝 659，稠密矩阵乘 657，MoE 分组矩阵乘 449。")
    y0 = f.header("冲 3 倍的预算：光把通信藏好只到 5.04 秒；主核的活也得削",
                  "256K，一步的毫秒数（profile 中位步）；竖线 ＝ 3 倍的目标 5100",
                  [(BL, "主核计算"), (RD, "主核在等"), (PU, "小核的活"), (GR, "目标")])
    PH = 84 + 5 * 64
    py = f.panel(0, y0, W, PH, "一步的账", BL)
    X0, SC = 300, 0.135
    rows = (("现在", "now"), ("主核计算", "tc"), ("小核 0", "sc0"), ("小核 1", "sc1"), ("按层段约束的下限", "seg"))
    CL = ("#1a73e8", "#4285f4", "#669df6", "#8ab4f8", "#aecbfa", "#c6dafc", "#d2e3fc")
    for i, (lab, k) in enumerate(rows):
        yy = py + 46 + i * 64
        f.t(X0 - 14, yy + 22, lab, INK, True, 14.5, "end")
        if k in ("now", "tc"):
            x = X0
            for j, (nm, v) in enumerate(N.DSA_BUD_TC):
                f.box(x, yy + 4, v * SC, 28, CL[j], CL[j], 2)
                if k == "tc" and v * SC > 70:
                    f.t(x + v * SC / 2.0, yy + 23, "%s %d" % (("稀疏核", "逐元素", "换布局", "矩阵乘")[j], v), "#fff" if j < 3 else BL, True, 11.5, "middle")
                x += v * SC
            if k == "now":
                f.box(x, yy + 4, B["wait"] * SC, 28, RD, RD, 2)
                f.t(x + B["wait"] * SC / 2.0, yy + 23, "等 %d" % B["wait"], "#fff", True, 12.5, "middle")
                x += B["wait"] * SC + 50 * SC
            f.t(x + 10, yy + 23, "%d" % (B[k]), BL if k == "tc" else INK, True, 14)
        elif k in ("sc0", "sc1"):
            f.box(X0, yy + 4, B[k] * SC, 28, PU, PU, 3)
            f.t(X0 + B[k] * SC + 10, yy + 23, "%d" % B[k], PU, True, 14)
        else:
            f.box(X0, yy + 4, B[k] * SC, 28, "none", OR, 3, sw=2, dash="5,3")
            f.t(X0 + B[k] * SC + 10, yy + 23, "%d：小核的活只能在本层段里藏" % B[k], OR, True, 14)
    xt = X0 + B["target"] * SC
    f.line(xt, py + 36, xt, py + PH - 62, GR, 2.4, dash="5,3", arrow=False)
    f.t(xt + 6, py + PH - 44, "3 倍的目标 5100：主核计算 5044 已经贴着它", GR, True, 14)
    f._pan = None
    yb = f.band(py + PH + 20, "warn", "能藏的最多藏到 5.04 秒；剩下要削主核计算本身，先从逐元素和换布局拷贝下手", [])
    yb = f.src(yb + 10,
               "实测（256K，同作业 profile 中位步 6451 毫秒）：主核计算按类别求和 5044（稀疏注意力主核核 1796、逐元素 1126、换布局与拷贝 659、稠密矩阵乘 657、MoE 分组矩阵乘 449、主核上的集合通信 203、蒸馏 152），"
               "主核等异步完成 1355，空闲约 50。小核的「活」是车道上算子持续时间之和，集合通信那部分含等其他卡的时间。",
               "本课推导：理想打包下限 ＝ max(5044, 3811, 3200) ＝ 5044，对应 15.31 ÷ 5.044 ≈ 3.04 倍；小核的活不离开它所在的层段时，逐段取三者最大再求和 ＝ 5228。"
               "逐层的数据依赖链（挑下标 → 收行 → 注意力 → 散射）没算进去，真实下限只会更高（推断）。这本账记在 profile 取的那一颗设备上。")
    f.save("fig8b-dsa-budget.svg", yb + 14)


def fig_slots():
    B, U = N.DSA_SCAT_BW, N.DSA_SCAT_UNIT
    f = Fig(W, "dKV 散射是小核上最大的一项。左：先量带宽锚点，两核纯搬运的顺序峰值 3.17 TB/s、间接 scatter-add 峰值 2.33 TB/s，生产核同配置 1.24 TB/s；"
               "现状按字节算 1.32 TB/s，是 scatter-add 峰值的 57%。中：拟合把一次调用 2.56 毫秒拆开，描述符加载延迟 42%、部分行字节 39%、累加缓冲读写约 10%、子 tile 遍历约 10%。"
               "右：每个向量子核只有 2 个在途加载槽时，每条加载的延迟都露在外面；提前到 4 槽，延迟被后面的加载盖住，每次调用 2.52 → 1.34 毫秒，加法顺序和写栅栏不变，输出逐位相同。")
    y0 = f.header("dKV 散射：在途加载 2 → 4 槽，一次调用快 47%",
                  "先量带宽锚点和利用率，再拆账，最后才动手；单卡单测，640 宽，回放形状的合成输入（生产核跑它 2.55 毫秒，profile 实测 2.56）",
                  [(GY2, "峰值锚点"), (BL, "生产核"), (RD, "加载在等（露在外面）"), (OR, "在途加载"), (PU, "加进累加区")])
    PH = 330
    W1, W2 = 430, 380
    # R15：面板底两行原来按 py（标题栏下沿）＋PH 算，落在下边框上；改按面板上沿 y0 算
    py = f.panel(0, y0, W1, PH, "Ⓐ 带宽锚点（两核，TB/s）", BL)
    rows = (("顺序搬运峰值", B["seq"], GY2), ("scatter-add 峰值", B["sadd"], GY2), ("现状（按字节）", B["now"], BL), ("同配置：16 行／2 槽", B["prod"], BL))
    X0, SC = 170, 62.0
    for i, (lab, v, col) in enumerate(rows):
        yy = py + 30 + i * 56
        f.t(X0 - 12, yy + 20, lab, INK, True, 13, "end")
        f.box(X0, yy + 4, v * SC, 24, col, col, 3)
        f.t(X0 + v * SC + 8, yy + 21, "%.2f" % v, col if col != GY2 else GY, True, 13)
    f.t(24, y0 + PH - 52, "利用率 ＝ 1.32 ÷ 2.33 ＝ %d%%：" % N.DSA_SCAT_UTIL, BL, True, 13.5)
    f.t(24, y0 + PH - 28, "已顶到同深度的上限，空间在加深在途", BL, False, 13)
    f._pan = None
    RX = W1 + 20
    py2 = f.panel(RX, y0, W2, PH, "Ⓑ 一次调用 2.56 毫秒由什么组成", OR)
    cols = (RD, BL, "#669df6", "#aecbfa")   # R15：「在等」统一红
    yy = py2 + 30
    for j, (nm, pc) in enumerate(N.DSA_SCAT_FIT):
        f.box(RX + 24, yy, pc * 4.4, 30, cols[j], cols[j], 3)
        f.t(RX + 24 + pc * 4.4 + 10, yy + 21, "%d%%　%s" % (pc, nm), INK, True, 13)
        yy += 48
    f.t(RX + 24, y0 + PH - 52, "每个范围多半只有一条描述符：", GY, False, 13)
    f.t(RX + 24, y0 + PH - 28, "2 槽时每条加载的延迟都露在外面", RD, True, 13)
    f._pan = None
    RX2 = RX + W2 + 20
    W3 = W - RX2
    py3 = f.panel(RX2, y0, W3, PH, "Ⓒ 每个子核的流水（示意）", GR)
    UU = 30.0
    for r, (lab, k, ms) in enumerate((("2 槽", 2, U[2]), ("4 槽", 4, U[4]))):
        yy = py3 + 40 + r * 120
        f.t(RX2 + 20, yy + 18, lab, INK, True, 14)
        x = RX2 + 70
        for i in range(4):
            if k == 2:
                lx = x + i * 3.0 * UU
            else:
                lx = x + i * 1.2 * UU
            f.box(lx, yy, 2.0 * UU, 20, "#fde1cd", OR, 3, sw=1)
            ax = lx + 2.0 * UU if k == 2 else x + 2.0 * UU + i * 1.2 * UU
            f.box(ax, yy + 26, 1.0 * UU, 20, PU, PU, 3)
        f.t(RX2 + 70, yy + 72, "单测每次调用 %.2f 毫秒" % ms, GR if k == 4 else GY, True, 13.5)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "只把加载提前，加法顺序和写栅栏不变：输出和 2 槽逐位相同；3 槽和 4 槽差不多，4 槽已顶到本地缓冲的容量", [])
    yb = f.src(yb + 10,
               "实测（单卡，一个设备的两颗小核）：纯搬运锚点由单独的带宽小程序测，规模照生产；顺序 HBM→小核共享 VMEM→HBM 每描述符 32 行／4 槽 3.17 TB/s，间接 scatter-add 进小核共享 VMEM 32 行／4 槽 2.33 TB/s，"
               "生产核的配置（16 行／2 槽）1.24 TB/s。现状：每次调用 HBM 字节 3.38 GB（由真实挑选回放统计）÷ 2.56 毫秒 ＝ 1.32 TB/s。",
               "拟合：对 28 种构造输入做最小二乘，时间 ≈ 每条描述符固定开销 ＋ 每字节 ＋ 每个被碰子 tile，平均误差 2.8%；每个范围的固定开销约为 0。"
               "加深在途：加载最多超前「槽数 − 1」条，可越过块尾的排空和写栅栏，加法仍按原顺序发；每个槽各有自己的加载和加法信号量。640 宽 2／3／4 槽每次 2.52／1.43／1.34 毫秒，输出与 2 槽逐元素逐位相同。子核各跑各的指令流，不是 GPU 的 warp；在途加载槽相当于 Triton 的 num_stages。")
    f.save("fig8b-dsa-slots.svg", yb + 14)


def fig_shift():
    P = N.DSA_SCAT_PATH
    f = Fig(W, "小核上省了 756 毫秒（两核合计），一步只省 200 毫秒。两颗小核并行，单核墙钟约省 370 毫秒；其中约 220 毫秒原本在关键路径上，"
               "约 150 毫秒本来就藏在主核计算底下（推断）；主核因为抢 HBM 慢了约 20 毫秒（推断）。256K 一步 6.518 → 6.318 秒，主核等待合计 1348 → 1126 毫秒；新瓶颈换成了和稀疏核无关的几项。")
    y0 = f.header("小核省 756 毫秒，一步只省 200：只有关键路径上的那一截兑现",
                  "每根条是上一根里还剩多少（毫秒）",
                  [(PU, "小核时间"), (BL, "关键路径"), (RD, "抵消"), (GR, "一步实际省")])
    PH = 50 + 58 * len(P)
    py = f.panel(0, y0, W, PH, "从小核省下的，到一步省下的", BL)
    X0, SC = 330, 0.95
    cols = (PU, PU, BL, RD, GR)
    for i, ((lab, v), col) in enumerate(zip(P, cols)):
        yy = py + 30 + i * 58
        f.t(X0 - 14, yy + 21, lab, INK, True, 14, "end")
        if v < 0:
            f.box(X0 + 200 * SC, yy + 4, -v * SC * 4, 26, RD, RD, 3)
            f.t(X0 + 200 * SC - v * SC * 4 + 10, yy + 22, "%d　（条长放大 4 倍）" % v, RD, True, 13.5)
        else:
            f.box(X0, yy + 4, v * SC, 26, col, col, 3)
            f.t(X0 + v * SC + 10, yy + 22, "%d" % v, col, True, 14)
    f.t(X0 + 220 * SC + 90, py + 30 + 2 * 58 + 22, "另约 150 本来就藏在主核计算底下（推断）", GY, False, 13)
    f._pan = None
    yb = f.band(py + PH + 20, "warn", "阿姆达尔定律加关键路径转移：省下的只有卡在关键路径上的那一截兑现；关键路径一换，下一刀就要换目标", [])
    yb = f.src(yb + 10,
               "实测（256K，同作业，第 12–21 步中位）：2 槽 6.518 秒、3 槽 6.326 秒、4 槽 6.318 秒（−3.1%），loss、梯度范数、indexer loss 24 步逐位。"
               "profile：dKV 散射的小核时间每步 861／778 → 461／422 毫秒；主核等异步完成合计 1348 → 1126 毫秒。",
               "推断：单核墙钟按两核各自省下的 400／356 毫秒取约 370；主核抢 HBM 变慢约 20 毫秒是由 222 毫秒等待减少与 200 毫秒步时减少之差推出，没单独验证。"
               "等待减少的大头：S 层反向散射 −60、F 层反向 128 宽散射 −41、排在散射后面的注意力权重重收 −33、S 层反向行收集 −29 毫秒。")
    f.save("fig8b-dsa-shift.svg", yb + 14)


def _r2(v):
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(v)).quantize(Decimal("0.01"), ROUND_HALF_UP))


def fig_rot():
    T = N.DSA_TOPK_T
    f = Fig(W, "top-k 第一级：每个 query 的 262,144 个 key 切 8 个列块，一次调用 8192 行分 256 波发给 32 个子核，每波 32 行。行号 ＝ query × 8 ＋ 列块号，"
               "原来第 w 波子核 flat 拿 w × 32 ＋ flat 行，所以子核永远拿同一个列块号；因果下前几个列块几乎都可见、后几个列块很多是空行，整次调用等最忙的子核。"
               "左：原映射每个子核一整列同色，错开以后每个子核把所有列块号轮一遍。右：单测，可见 1/4、1/2、3/4 时原映射都是 2.91 毫秒，错开后 1.11、1.69、2.31 毫秒，全可见不变。")
    y0 = f.header("top-k 子核错开一位：时间终于跟着工作量走",
                  "左：前 8 个子核 × 前 8 波（示意，可见一半时），格子颜色深 ＝ 这一行要扫满，浅 ＝ 空行；右：第一级每次调用的毫秒数（单测）",
                  [(BL, "要扫满的行"), ("#d2e3fc", "空行"), (GY2, "原映射"), (GR, "每波错开一位")])
    PH = 360
    LW = 700
    py = f.panel(0, y0, LW, PH, "Ⓐ 谁拿到哪个列块（示意：前 4 个列块可见）", BL)
    CS = 26
    for g, (title, rot, gx) in enumerate((("原映射：子核 flat 拿列块号 flat", 0, 40), ("错开：第 w 波拿 (flat ＋ w) % 32", 1, 370))):
        f.t(gx, py + 26, title, GR if rot else RD, True, 13)
        for w in range(8):
            for ln in range(8):
                sl = (ln + w * rot) % 8
                col = BL if sl < 4 else "#d2e3fc"
                f.box(gx + 30 + ln * CS, py + 44 + w * CS, CS - 3, CS - 3, col, col, 2)
                f.t(gx + 30 + ln * CS + (CS - 3) / 2.0, py + 44 + w * CS + 16, str(sl), "#fff" if sl < 4 else BL, True, 11, "middle")
            f.t(gx + 24, py + 44 + w * CS + 16, "w%d" % w, GY, False, 11, "end")
        f.t(gx + 30, py + 44 + 8 * CS + 22, "每列 ＝ 一个子核；格里数字是列块号", GY, False, 12)
        f.t(gx + 30, py + 44 + 8 * CS + 48, ("左边四个子核一直满、右边四个一直空" if not rot else "每个子核满空各半，一起做完"), RD if not rot else GR, True, 13)
    f._pan = None
    RX = LW + 24
    RWd = W - RX
    py2 = f.panel(RX, y0, RWd, PH, "Ⓑ 第一级每次调用（毫秒）", GR)
    X0, SC = RX + 110, 140.0
    for i, (k, lab) in enumerate((("1/4", "可见 1/4"), ("1/2", "可见 1/2"), ("3/4", "可见 3/4"), ("1", "全可见"))):
        yy = py2 + 24 + i * 68
        f.t(X0 - 12, yy + 26, lab, INK, True, 13.5, "end")
        a, b = T[k]
        f.box(X0, yy + 4, a * SC, 20, GY2, GY2, 3)
        f.t(X0 + a * SC + 8, yy + 19, _r2(a), GY, True, 12.5)       # R16：2.905 四舍五入写 2.91（%.2f 会给 2.90，跟 aria、正文对不上）
        f.box(X0, yy + 28, b * SC, 20, GR, GR, 3)
        f.t(X0 + b * SC + 8, yy + 43, _r2(b), GR, True, 12.5)
    f.t(RX + 20, py2 + PH - 44, "错开后 t ≈ %.2f ＋ %.2f × 可见比例：接近理想" % N.DSA_TOPK_FIT, GR, True, 13)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "利用率低未必是字节不够：时间不跟着工作量变，就去查活是怎么分的", [])
    yb = f.src(yb + 10,
               "实测（单卡单测，一个设备的两颗小核，第一级核时间取自 profiler，3 次中位）：1024 个 query × 262,144 个 key，切成 8 个列块、每块 32,768 列，每行选 top-2048；"
               "每个子核把一个列块 128 KB 搬进本地小内存，直方图法（分数当整数位，先按高位数一遍定区间，最多细分 3 级）扫描，只扫可见部分。两种映射的挑选结果逐元素相同。",
               "生产里第一级每次约 1.83 毫秒、每步 176 次，每颗小核每步约 323 毫秒；有效带宽只占顺序峰值的 21%，不卡在字节上。"
               "按生产的全可见时间和平均可见比例 0.5 推算，每颗小核每步约省 115 毫秒；上卡 −107 毫秒。为什么错一格比蛇形（正一次反一次）稳：蛇形只在负载随列块号线性变化时才平衡，错一格让每个子核把所有列块号轮一遍，不依赖分布形状。")
    f.save("fig8b-dsa-rot.svg", yb + 14)


if __name__ == "__main__":
    fig_uni()
    fig_order()
    fig_feq()
    fig_fence()
    fig_flat()
    fig_pot()
    fig_budget()
    fig_slots()
    fig_shift()
    fig_rot()
