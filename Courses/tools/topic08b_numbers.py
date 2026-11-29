# -*- coding: utf-8 -*-
"""专题九 · GPU→TPU 训练性能优化 —— 全讲的数字（唯一来源）。

⛔ 公开仓库闸门：这里只放数，不放作业名、机器名、仓库名、源码文件名。
   每个数的原始出处（哪一份日志、哪一份 profile）记在作者的私有出处台账里，这里只写口径。
⭐ 数字只在这里写一次；图脚本、课件、讲义都 import 这里。
"""

# ── 本讲的模型：公开的 Hy4（Hugging Face 模型卡 https://huggingface.co/tencent/Hy4，2026-11 开源）──────────────
# 只放结构；训练配方（序列长度、上下文并行、每设备 token、优化器、精度开关）和切片规模是项目数据，不在这里。
MC_TOTAL_B, MC_ACTIVE_B = 770, 49                # 语言主干总参 / 每 token 激活（十亿）
MC_LAYERS, MC_DENSE, MC_MOE = 78, 1, 77           # 主干层数：第 1 层稠密 FFN，其余 77 层 MoE
MC_EXPERTS, MC_SHARED, MC_TOPK = 256, 1, 8        # 每个 MoE 层：路由专家 / 共享专家 / 每个 token 挑几个
MC_HIDDEN, MC_EXPERT_FF = 6144, 2048              # 隐藏维 / 专家中间维
MC_HEADS, MC_QLORA, MC_KVLORA = 64, 2048, 512     # MLA：头数、q 压缩维、kv 压缩维
MC_IHC = 4                                        # iHC 残差流路数
MC_VIT_LAYERS, MC_VIT_HIDDEN = 40, 1536           # 视觉塔
MC_VOCAB = 120832
assert MC_DENSE + MC_MOE == MC_LAYERS
# 一个 MoE 层全部专家权重（BF16）：256 × 3 块 × 6144 × 2048 × 2 字节 ≈ 19.3 GB（本课推导）
MC_LAYER_EXPERT_GB = MC_EXPERTS * 3 * MC_HIDDEN * MC_EXPERT_FF * 2 / 1e9
assert abs(MC_LAYER_EXPERT_GB - 19.33) < 0.01, MC_LAYER_EXPERT_GB
# 本讲的两种测试底座：20 层（截前 20 层）／半层（39 层主干 ＋ 视觉塔 20 层 ＋ MTP 头，每设备负担和 128 片全量一样）
BASE_SH_LAYERS, BASE_DP_LAYERS, BASE_DP_VIT = 20, 39, 20
assert BASE_DP_LAYERS * 2 == MC_LAYERS and BASE_DP_VIT * 2 == MC_VIT_LAYERS

# ── 峰值：每设备 BF16 ─────────────────────────────────────────────
# 每设备 BF16 峰值取 1155 TFLOP/s：MaxText 日志和项目报告用的常数（v7x 每芯片公开值 2,307 ÷ 2 ＝ 1153.5，差 0.13%）。
PEAK_CHIP = 2307.0
PEAK_DEV = 1155.0

# ── 截层对照：一步多长、有用计算多少（实测，主机日志） ─────────────────
# 64 片 v7x，半层底座（用来近似更大规模时每个设备的负担）；真实图文数据，滤掉超过 8K 的长文档。
# 窗口：这一格跑 22 步，取第 13–20 步（前几步是预热，第 11 步抓 profile、第 12 步写 profile，都不计）。
CTL_STEPS_13_20 = [5.318, 5.304, 5.301, 5.309, 5.316, 5.314, 5.315, 5.313]           # 秒，逐步主机计时
CTL_EFF_TF_13_20 = [672.412, 673.011, 672.634, 672.235, 676.974, 677.510, 669.923, 673.487]   # 每设备每步有效运算量，TFLOP
CTL_STATIC_TF = 1142.672                       # 同一格按静态公式记的每设备每步运算量（第二节用）
CTL_STEP = sum(CTL_STEPS_13_20) / len(CTL_STEPS_13_20)
CTL_EFF_TF = sum(CTL_EFF_TF_13_20) / len(CTL_EFF_TF_13_20)
assert abs(CTL_STEP - 5.311) < 0.001, CTL_STEP
assert abs(CTL_EFF_TF - 673.5) < 0.1, CTL_EFF_TF
IDEAL_S = CTL_EFF_TF / PEAK_DEV                # 理想步时：有用计算全按峰值跑
CTL_MFU = CTL_EFF_TF / CTL_STEP / PEAK_DEV     # 有效 MFU
GAP_X = CTL_STEP / IDEAL_S
assert abs(IDEAL_S - 0.583) < 0.001, IDEAL_S
assert abs(CTL_MFU - 0.1098) < 0.0002, CTL_MFU
assert abs(GAP_X - 9.11) < 0.01, GAP_X

# ── 同一格、profile 里的一步（第 11 步，一颗芯片上的设备 0）：主核的时间去哪了 ──
# 每个叶子算子的自身时间按「在算 / 停着等通信」两类加总；两类之和与设备步之差是空闲。
PROF_DEVSTEP_MS = 5247.806
PROF_COMPUTE_MS = 3180.4                       # 主核在算（矩阵乘、注意力、胶水、优化器……）
PROF_WAIT_MS = 2066.0                          # 主核停着等集合通信（含同步集合）
PROF_IDLE_MS = PROF_DEVSTEP_MS - PROF_COMPUTE_MS - PROF_WAIT_MS
assert 0 < PROF_IDLE_MS < 3, PROF_IDLE_MS
HOST_MINUS_DEV_MS = CTL_STEP * 1000 - PROF_DEVSTEP_MS     # 主机一步比设备一步长出来的（本课推导：两个数取的步不同）
assert 55 < HOST_MINUS_DEV_MS < 70, HOST_MINUS_DEV_MS
COMPUTE_OVER_IDEAL = PROF_COMPUTE_MS / (IDEAL_S * 1000)
assert abs(COMPUTE_OVER_IDEAL - 5.45) < 0.02, COMPUTE_OVER_IDEAL

# ── 同一份 profile 里的一层反向（某一层 MoE），三条车道的时间线 ──
# 窗口从这一层「专家梯度 reduce-scatter（gate/up 那一组）」在小核 1 上开始算起，到下一层同一事件开始，79.6 ms。
# 只列 ≥ 0.3 ms 的事件。类：egrad＝专家梯度 reduce-scatter（FP32）；ew＝专家权重 all-gather；tok＝token 收发；
# dense＝稠密层权重 all-gather；small＝小集合与数据重排（每条约 0.3–1 ms）。
LAYER_MS = 79.6
SC1 = [(0.0, 16.2, "egrad", "专家梯度 RS（gate/up）"), (19.6, 0.4, "small", ""),
       (23.8, 0.4, "small", ""), (24.2, 0.4, "small", ""), (24.6, 0.4, "small", ""), (24.9, 0.4, "small", ""),
       (25.3, 0.4, "small", ""), (25.7, 0.4, "small", ""), (26.3, 0.3, "small", ""), (27.5, 1.0, "small", ""),
       (28.5, 0.9, "small", ""), (33.7, 1.6, "tok", ""), (37.6, 8.1, "ew", "专家权重 AG（gate/up）"),
       (46.3, 4.1, "ew", "AG（down）"), (50.9, 2.0, "tok", ""), (54.3, 1.7, "tok", ""),
       (61.5, 8.4, "egrad", "专家梯度 RS（down）"), (70.4, 2.1, "tok", "")]
SC0 = [(18.7, 0.4, "dense", ""), (19.6, 0.4, "small", ""), (23.8, 0.4, "small", ""), (24.2, 0.4, "small", ""),
       (24.6, 0.4, "small", ""), (24.9, 0.4, "small", ""), (25.3, 0.4, "small", ""), (25.7, 0.4, "small", ""),
       (26.3, 0.3, "small", ""), (26.6, 0.9, "small", ""), (27.5, 1.0, "small", ""), (28.5, 0.9, "small", ""),
       (29.6, 0.4, "dense", ""), (30.0, 0.4, "dense", ""), (76.1, 0.4, "dense", "")]
TC_WAITS = [(6.1, 10.1, "egrad"), (40.1, 5.6, "ew"), (47.8, 2.6, "ew"), (50.9, 2.0, "tok"),
            (54.3, 1.7, "tok"), (66.3, 3.6, "egrad"), (70.4, 2.1, "tok")]
LAYER_WAIT = sum(d for _s, d, _k in TC_WAITS)
LAYER_COMPUTE = LAYER_MS - LAYER_WAIT
SC1_BUSY = sum(d for _s, d, _k, _l in SC1)
SC0_BUSY = sum(d for _s, d, _k, _l in SC0)
assert abs(LAYER_WAIT - 27.7) < 0.05 and abs(LAYER_COMPUTE - 51.9) < 0.05, (LAYER_WAIT, LAYER_COMPUTE)
assert SC1_BUSY < LAYER_MS * 0.7, SC1_BUSY     # 小核 1 不满：一层 79.6 ms 里只忙约六成
# 同一份 profile、反向各层的中位数（逐层切出来再取中位）：每层 79.7 ms，主核在算 50.2、在等 29.5，小核 0 忙 9.3、小核 1 忙 52.3
MED_LAYER, MED_COMPUTE, MED_WAIT, MED_SC0, MED_SC1 = 79.7, 50.2, 29.5, 9.3, 52.3
assert abs(MED_COMPUTE + MED_WAIT - MED_LAYER) < 0.05

# 这一层里挑三条通信，看「藏住 / 露出」：(名字, 开始, 时长, 主核开始等的时刻 或 None)
HIDE = [("token 收发（all-gather）", 33.7, 1.6, None),
        ("专家权重 all-gather（gate/up）", 37.6, 8.1, 40.1),
        ("专家梯度 reduce-scatter（gate/up，FP32）", 0.0, 16.2, 6.1)]
for _n, _s, _d, _w in HIDE:
    if _w is not None:
        assert any(abs(w - _w) < 0.05 and abs(w + d - (_s + _d)) < 0.05 for w, d, _k in TC_WAITS), _n

# ── 开场大表要用的数（各节正文再细讲；原始出处都在私有出处台账）──────────────
SAME_RUN_STATIC_MFU, SAME_RUN_EFF_MFU = 18.64, 10.30      # 第二节：同一次运行两种口径（%）
PREPACK_EFF_BEFORE, PREPACK_EFF_AFTER = 325.18, 386.56    # 第二节：换预打包数据，有效分子（TFLOP，截层窗口）
NOOP_LO, NOOP_HI = 5.309, 5.310                           # 第二节：同一分配里四格程序与对照逐条相同
DSV3_DEEP_S, OURS_DEEP_S = 5.842, 5.470                        # 第三节：同条件，同样层数
LADDER = [("FP8 → BF16", 1.34), ("专用实现 → 通用实现", 1.49), ("序列 32K ＋ 上下文并行 8", 1.41),
          ("Muon 代替 AdamW", 1.19), ("FP32 精度开关", 1.11)]
LADDER_PROD = 1.0
for _n, _x in LADDER:
    LADDER_PROD *= _x
assert abs(LADDER_PROD - 3.72) < 0.01, LADDER_PROD
BLOCKS_HEAVY, BLOCKS_LIGHT = 66, 8                        # 第三节：只录一颗芯片时，两边那颗各算了多少个子块
ATTN_SAVED_MS, STEP_SAVED_MS = 672, 148                   # 第四节
LAYER_WAIT_AFTER = 8.5                                    # 第五节：每层反向主核等待 29.5 → 8.5 ms
SINGLE_A, SINGLE_B, COMBO = 6.5, 5.7, 16.9                # 第五节（%）
FUSED_SAVED_MS, FUSED_STEP_MS = 183, 107                  # 第七节：iHC 融合核（省约 183：本体 −84.7、相邻约 −70、零散约 −28）
WO_COMPUTE_MS, WO_WAIT_MS, CHAIN_DELTA_MS = 116, 136, 6   # 第六节：不重算
BUNDLE_OLD, BUNDLE_NEW = 39, 202                          # 第八节：热循环每趟指令包（0.0.46 对 0.0.53.1，离线单核实测；作者调优记录 1B.3。结论段里的「约 41 → 198–202」是约数和区间，以表为准）
A2A_N, A2A_MS = 97, 350                                   # 第八节：只取整到十位（跟 7.3 的 347.6 是不同的两次读数，不当两个数报）
NOOP_FLAGS, ALL_FLAGS = 5, 8                              # 第七节
INTERP_S, REF_S = 1.68, 1.346                             # 第七节：解释循环 vs 原样
NEWLIB_OLD_S, NEWLIB_NEW_S = 1.3464, 1.517                # 第八节：只换软件镜像
NEWLIB_SLOW = NEWLIB_NEW_S / NEWLIB_OLD_S - 1
assert abs(NEWLIB_SLOW - 0.127) < 0.001, NEWLIB_SLOW
BEST_S = 4.147                                            # 收尾：当前最好（第 5–9 步；待入台账）
CTL_S_K13 = 5.313
LINK_GBS = 186                                            # 第五节：专家权重链每设备带宽
AG2SC_CTL, AG2SC_S = 4.415, 4.467                        # 第五节：两颗小核一起收
BARRIER_S = 4.946                                         # 第六节：只加屏障（对照 5.311）
A2A_SAVED_MS = 64                                         # 第六节


def show(x):
    """正文里落地的写法。"""
    if isinstance(x, float):
        return ("%.3f" % x).rstrip("0").rstrip(".")
    return str(x)


# 正文常用写法
IDEAL_T = "%.2f" % IDEAL_S                 # 0.58
CTL_T = "%.2f" % CTL_STEP                  # 5.31
GAP_T = "%.1f" % GAP_X                     # 9.1
MFU_T = "%.1f%%" % (CTL_MFU * 100)         # 11.0%
EFF_TF_T = "%.1f" % CTL_EFF_TF             # 673.5
COMPUTE_T = "%.2f" % (PROF_COMPUTE_MS / 1000)   # 3.18
WAIT_T = "%.2f" % (PROF_WAIT_MS / 1000)         # 2.07


# ── 第二节：分子 ─────────────────────────────────────────────────────
# 截层，第 5–9 步：静态分子与有效分子的五项差（占静态分子的百分比）
NUM_STATIC_SH = 608.55
NUM_EFF_SH = 325.18
NUM_ITEMS = [("跨文档的注意力", -41.7), ("填充", -8.2), ("静态公式漏计的 MTP 输出头", +2.8), ("视觉塔（按实际图像块）", +0.6)]
_chk = NUM_STATIC_SH * (1 + sum(p for _n, p in NUM_ITEMS) / 100)
assert abs(_chk - NUM_EFF_SH) < 1.0, _chk            # 百分比是四舍五入的，差在 1 TFLOP 以内
NUM_EFF_FRAC_SH = NUM_EFF_SH / NUM_STATIC_SH
assert abs(NUM_EFF_FRAC_SH - 0.534) < 0.002
# 第一节那一格：静态 1142.672、有效 673.5
NUM_EFF_FRAC_HALF = CTL_EFF_TF / CTL_STATIC_TF
assert abs(NUM_EFF_FRAC_HALF - 0.589) < 0.002, NUM_EFF_FRAC_HALF
PAIR_FRAC_OLD, PAIR_FRAC_PK = 0.084, 0.112            # 文档内配对占整行因果：在线打包数据 / 预打包数据（第 5–9 步）
DOCS_PER_ROW = 28
KEPT_BLOCK_FRAC = 0.242                               # 预打包数据某一步平均每设备保留的子块占满因果（1024×1024 块）
PREPACK_STEP_OLD, PREPACK_STEP_NEW = 3.105, 3.031     # 截层，同一分配：在线打包 → 预打包，步时
PREPACK_PAD_OLD, PREPACK_PAD_NEW = 12.6, 0.36         # 填充（%）

# ── 第二节：尺子 ─────────────────────────────────────────────────────
# 同一分配（同一个作业、同一批机器）：对照 ＋ 四格程序与对照逐条相同（只差步数常量）
SAME_ALLOC = [("对照", 5.311), ("开关 A（程序相同）", 5.309), ("开关 B（程序相同）", 5.310),
              ("开关 C（程序相同）", 5.309), ("开关 D（程序相同）", 5.310)]
RULER_SAME = max(v for _n, v in SAME_ALLOC) - min(v for _n, v in SAME_ALLOC)
assert abs(RULER_SAME - 0.002) < 1e-9
RULER_SAME_PCT = RULER_SAME / 5.311 * 100
# 跨作业：同一配置、同一份数据，不同作业（不同时间、可能不同机器）里的对照格
CROSS_JOB = [5.300, 5.311, 5.313, 5.311, 5.313, 5.308, 5.310, 5.314, 5.315, 5.318]
RULER_CROSS = max(CROSS_JOB) - min(CROSS_JOB)
assert abs(RULER_CROSS - 0.018) < 1e-9
RULER_CROSS_PCT = RULER_CROSS / 5.309 * 100
LEGALIZER_S, SML_S = 5.166, 5.093                     # 同一分配里两条生效的开关
LEG_X = (5.311 - LEGALIZER_S) / RULER_SAME
assert abs(LEG_X - 72.5) < 0.1, LEG_X

# ── 第二节：测量陷阱 ─────────────────────────────────────────────────
FIRSTCELL_SLOW_PCT = 3.0       # 作业第一格整体偏慢的一次实例
PROFILE_STEP_EXTRA_S = 0.3     # 抓 profile 那一步主机多出的时间
PIPE_FAKE_S, PIPE_SLOW_S = 1.379, 2.0   # 数据管线供不上：那一格报 1.379 s，第 4–11 步约 2.0 s
VIT_INFL_BEFORE, VIT_INFL_AFTER = 27.5, 5.6   # 合成数据塞满图像槽：「加视觉塔」+27.5% → 槽数按真实比例 +5.6%

KEPT_BLOCK_FRAC_T = "%.1f%%" % (KEPT_BLOCK_FRAC * 100)
PAIR_FRAC_PK_T = "%.1f%%" % (PAIR_FRAC_PK * 100)


# ── 第三节：参照阶梯（公开模型 DeepSeek V3，64 片 v7x；每一步只改一个条件，前后两格都是实测）──
UP_README_S, UP_README_MFU = 4.24, 48.85            # 上游公开 README：61 层 ＋ MTP，全量 FP8，序列 8192，每设备 8192 token
UP_REPRO_S, UP_REPRO_MFU = 4.133, 50.15             # 我们在自己的 64 片 v7x 上复现（同一口径）：原样 → 关 bf16 传播 → 内存开关取上游 C4 值
UP_RAW_S, UP_NOBF16P_S = 5.473, 4.198              # 我们环境里原样跑；关 bf16 传播（上游 16K 配方用的开关）
assert abs(1 - UP_NOBF16P_S / UP_RAW_S - 0.233) < 0.001 and abs(1 - UP_REPRO_S / UP_NOBF16P_S - 0.015) < 0.001
LADDER_STEPS = [   # (条件, 前一格步时, 后一格步时, 在哪一格上量的)
    ("FP8 → BF16", 4.198, 5.631, "61 层、序列 8K"),
    ("上游专用实现 → 通用实现", 1.149, 1.712, "截 16 层、序列 4K、BF16"),
    ("序列 4K → 32K，加上下文并行 8", 1.712, 2.418, "同上"),
    ("加 FP32 精度开关（几处中间结果按 32 位算）", 2.418, 2.682, "在 32K 那格上单加"),
    ("AdamW → Muon", 2.418, 2.869, "在 32K 那格上单加"),
]
LADDER_X = [b / a for _n, a, b, _w in LADDER_STEPS]
for _x, _want in zip(LADDER_X, (1.34, 1.49, 1.41, 1.11, 1.19)):
    assert abs(_x - _want) < 0.006, (_x, _want)
LADDER_PROD2 = 1.0
for _x in LADDER_X:
    LADDER_PROD2 *= _x
assert abs(LADDER_PROD2 - 3.72) < 0.03, LADDER_PROD2
# 同条件直接对照：DeepSeek V3 结构叠满本讲模型的条件（同代码、同开关、32K ＋ CP 8、每设备 4096 token、同一批文档）
SAME_SH = (3.019, 11.11, 2.731, 12.25)    # DSv3 步时、有效 MFU，本讲模型步时、有效 MFU（较短的截层）
SAME_DP = (5.842, 10.30, 5.470, 11.11)    # 较长的截层
assert abs(1 - SAME_SH[2] / SAME_SH[0] - 0.095) < 0.002 and abs(1 - SAME_DP[2] / SAME_DP[0] - 0.064) < 0.002
# 按关键路径修正后，本讲模型相对 DeepSeek V3 多花／占便宜的（同样层数，ms，推断）
SELF_SLOW = [("iHC：4 路残差（含每层一次同步 all-reduce）", +248), ("注意力：数据因素", +116), ("视觉塔", +118),
             ("优化器", +83), ("专家矩阵乘与胶水（隐藏维更窄）", -180), ("对方那条代码路径的负载均衡同步", -221)]
SAME_TOTAL_DIFF_MS = -370    # 同条件总差：本讲模型快约 0.37 秒（较长的截层，按最忙设备修正后的估计）
# 只录一颗芯片：这一步、这颗芯片执行的子块数与前向耗时
BUSY_OURS_BLOCKS, BUSY_THEIRS_BLOCKS, BUSY_THEIRS_MAX = 66, 8, 46
FULL_CAUSAL_BLOCKS = 66                          # 32K ÷ 1024 = 32 块，32 × 33 ÷ 2 ÷ 8 = 66
FWD_MS_OURS, FWD_MS_THEIRS = 9.31, 2.37
FWD_SPEED_RATIO = 1.7                            # 按各自执行的块、按运算量折算的前向速度：本讲模型约是对方的 1.7 倍
FWD_TFS_OURS, FWD_TFS_THEIRS = 487, 290          # 按各自执行的块折算的前向速度（TFLOP/s）
GF_PER_BLOCK_OURS, GF_PER_BLOCK_THEIRS = 68.7, 85.9   # 每个子块前向的运算量（GFLOP），两边头数、头维不同
assert abs(BUSY_OURS_BLOCKS * GF_PER_BLOCK_OURS / FWD_MS_OURS - FWD_TFS_OURS) < 2
assert abs(BUSY_THEIRS_BLOCKS * GF_PER_BLOCK_THEIRS / FWD_MS_THEIRS - FWD_TFS_THEIRS) < 2
assert abs(FWD_TFS_OURS / FWD_TFS_THEIRS - FWD_SPEED_RATIO) < 0.05
NAIVE_SLOW_X = 2.3
UNIT_FAST_LO, UNIT_FAST_HI = 1.4, 1.6
# 开关不能照搬
FLAGS_ON_DSV3_PCT = 1.7        # 本讲模型的整套运行库开关放到 DeepSeek V3 上：慢 1.7%
NOBF16P_DSV3_PCT, NOBF16P_OURS_PCT = 23, 1.6   # 关 bf16 传播：DeepSeek V3 快 23%，本讲模型截层慢 1.6%
SAME_SH_0, SAME_SH_1, SAME_SH_2, SAME_SH_3 = SAME_SH
SAME_DP_0, SAME_DP_1, SAME_DP_2, SAME_DP_3 = SAME_DP
# 「专用 → 通用」那一刀逐算子拆账（截 16 层，+561 ms）：那一格通用实现没开、我们配置里早有等价物的几项
X149_TOTAL_MS = 561
X149_CONFIG = [("矩阵乘分块与两份权重拼成一个核", 133), ("路由权重在缓冲上做乘法", 120),
               ("token 重排按最坏缓冲整块读写", 100), ("两份梯度在缓冲上相加", 46)]
X149_CONFIG_MS = sum(v for _n, v in X149_CONFIG)
X149_CONFIG_FRAC = X149_CONFIG_MS / X149_TOTAL_MS
assert X149_CONFIG_MS == 399 and abs(X149_CONFIG_FRAC - 0.71) < 0.01
X149_REST_MS = X149_TOTAL_MS - X149_CONFIG_MS   # 两种实现真正的差（本课推导：561 − 399）
# 逐项对账（私有拆账记录）：配置四项 399 ＋ 真差三项 53/75/78 ＋ 零碎 28 − 等待 26 − 同步集合 34 ＝ 573，对实测 561
X149_REAL = [("激活函数没有只算有效行的专用核", 53), ("专家权重转置拷贝", 75), ("注意力投影的融合核与块配置", 78)]
X149_MISC, X149_WAIT, X149_SYNC = 28, -26, -34
X149_SUM = X149_CONFIG_MS + sum(v for _n, v in X149_REAL) + X149_MISC + X149_WAIT + X149_SYNC
assert X149_SUM == 573 and X149_REST_MS == 162


# ── 第四节：滤掉长文档 ───────────────────────────────────────────────
CAP_PK_S, CAP_CAP_S = 5.448, 5.300            # 同一分配，第 12–19 步：原数据 → 滤掉超过 8K 的长文档
CAP_SAVED_MS = round((CAP_PK_S - CAP_CAP_S) * 1000)
assert CAP_SAVED_MS == 148
CAP_PCT = (1 - CAP_CAP_S / CAP_PK_S) * 100
assert abs(CAP_PCT - 2.7) < 0.05
BUSY_BLOCKS_PK, BUSY_BLOCKS_CAP = 59.5, "13–18"   # 第 12–19 步最忙设备的子块数（原数据平均；滤长以后的范围）
CAP_UPPER_MS = 578                            # 按每子块实测耗时 × 层数推的上限（推断）
# 同一配置，一颗最忙的芯片（66 个子块）对一颗轻的芯片（7 个子块），各自 profile 里的一步
HL_ATTN = (896, 223)
HL_WAIT = (518, 1059)
HL_STEP_DIFF = 195
HL_HEAVY_STEP = 5444.7
HL_LIGHT_STEP = HL_HEAVY_STEP - HL_STEP_DIFF
assert abs((HL_ATTN[0] - HL_ATTN[1]) - 672) <= 1   # 两个读数各自四舍五入，原文写 −672
HL_NET = (HL_ATTN[0] - HL_ATTN[1]) - (HL_WAIT[1] - HL_WAIT[0])
assert abs(HL_NET - 131) <= 2, HL_NET
BUF_PK, BUF_CAP = "1.27–2.30", "1.26–1.41"    # 所需缓冲倍数最大值：滤长以后 MoE 更均衡
# 旁证：同一个现象另外两次
SIDE_SMALL = (1087, 39)       # 同项目另一个较小的模型：注意力省 1087 ms，一步只省 39 ms
SIDE_EARLY = (340, 78)        # 本模型更早一档（小核队列满的时候）：注意力反向跳块，同一对格的 profile 里注意力两颗核少算约 340 ms（反向 361.8→105.2、前向 122.1→38.1，合计 340.6），步时只快 78 ms（3.574→3.496 s）
SIDE_SMALL_0, SIDE_SMALL_1 = SIDE_SMALL
SIDE_EARLY_0, SIDE_EARLY_1 = SIDE_EARLY


# ── 第五节：链卡在链路上 ─────────────────────────────────────────────
# 同一类集合通信的五种组合：每设备实收字节（MB）、单次耗时（ms）
LINK_ROWS = [("专家权重收集，BF16，单核", 755, 4.06), ("专家梯度规约，BF16，双核", 755, 4.04),
             ("专家权重收集，BF16 两份拼一起，单核", 1510, 8.13), ("专家梯度规约，FP32，单核", 3020, 16.19),
             ("专家梯度规约，FP32 另一份，单核", 1510, 8.18)]
LINK_BW = [mb / ms for _n, mb, ms in LINK_ROWS]       # MB/ms ＝ GB/s
assert all(184 <= x <= 188 for x in LINK_BW), LINK_BW
LINK_BW_SRC = [186, 187, 186, 186, 185]               # 出处表里写的折合值（作者记录按实际字节算，第四个点记 186）
AG2SC_PCT = (AG2SC_S / AG2SC_CTL - 1) * 100
assert abs(AG2SC_PCT - 1.2) < 0.05
# 砍一刀：梯度 BF16 ＋ 两条生效开关（同一分配，第 5–9 步对对照第 13–20 步）
COMBO_CTL, COMBO_S = 5.311, 4.413
# 反向每层（各层中位数）：对照 → 合开
LAYER_BEFORE = dict(interval=79.7, compute=50.2, wait=29.5, sc0=9.3, sc1=52.3)
LAYER_AFTER = dict(interval=58.4, compute=49.9, wait=8.5, sc0=21.6, sc1=40.6)
RS_WALL_BEFORE, RS_WALL_AFTER = 24.6, 12.0        # 每层专家梯度规约在小核上的墙钟（ms）
BWD_WAIT_BEFORE, BWD_WAIT_AFTER = 1127.3, 247.1   # 整步：反向段主核等通信（ms）
CONCAT_COST_MS = 197.5                            # 代价：两份权重改在运行时拼接，主核多算
# 一加一大于二？
PK_SINGLE_A, PK_SINGLE_B = 6.5, 5.7               # 旧数据上单测（%）
F5_CAP_CTL, F5_CAP_S = 5.308, 4.650               # 新数据上重测梯度 BF16（另一个作业）
F5_CAP_PCT = (1 - F5_CAP_S / F5_CAP_CTL) * 100
assert abs(F5_CAP_PCT - 12.4) < 0.05
LEG_PCT, SML_PCT = 2.7, 4.1
PRED_MULT = COMBO_CTL * (F5_CAP_S / F5_CAP_CTL) * (1 - LEG_PCT / 100) * (1 - SML_PCT / 100)
assert abs(PRED_MULT - 4.34) < 0.01, PRED_MULT
RS_WAIT_PK, RS_WAIT_CAP = 153.2, 499.7            # 专家梯度规约的主核等待：旧数据最忙那颗 vs 新数据
NOPREC_CTL, NOPREC_S = 5.313, 4.745               # （正文不用 4.759 当实测：它是三项单测相减推出来的）不含精度改动的一组：两条开关 ＋ iHC 里 MoE 分支的输出不重算
WO_SINGLE_S = 5.120
NOPREC_PRED = NOPREC_CTL - (5.311 - LEGALIZER_S) - (5.311 - SML_S) - (5.311 - WO_SINGLE_S)
assert abs(NOPREC_PRED - 4.759) < 0.002, NOPREC_PRED
# 藏 vs 缩
CHAIN_SC_MS, CHAIN_EXPOSED_MS = 1389, 381
FWD_SC0_BUSY, FWD_TC_COMPUTE, FWD_SC1_BUSY = 18.57, 18.65, 0.59   # 前向每层：小核 0 的队列和主核计算一样长
SPLIT_CTL, SPLIT_S = 4.415, 4.280
SPLIT_PCT = (1 - SPLIT_S / SPLIT_CTL) * 100
assert abs(SPLIT_PCT - 3.1) < 0.05


# ── 第六节：调度 ─────────────────────────────────────────────────────
BAR_CTL_S, BAR_S = 5.311, 4.946               # 只加一道屏障（另一个作业的同配置对照 → 本作业）
BAR_PCT = (1 - BAR_S / BAR_CTL_S) * 100
assert abs(BAR_PCT - 6.9) < 0.05
# profile 第 11 步按时间段切（ms）：对照 → 加屏障
# 图上五段给了绝对毫秒（半层 39 层本来就公开，反推层数不泄密）；这里登记变化比例
BAR_PHASES = [("前向之前", -36), ("前向循环", 0), ("前后向之间", +8), ("反向循环", -12), ("优化器段", +4)]   # %
BAR_PHASES_MS = [("前向之前", 180.1, 114.4), ("前向循环", 920.8, 920.8), ("前后向之间", 142.2, 153.7),
                 ("反向循环", 2950.0, 2599.4), ("优化器段", 1055.6, 1094.9)]
assert abs(sum(a for _n, a, _b in BAR_PHASES_MS) - 5248.7) < 0.2 and abs(sum(b for _n, _a, b in BAR_PHASES_MS) - 4883.2) < 0.2
for (_n, _p), (_n2, _a, _b) in zip(BAR_PHASES, BAR_PHASES_MS):
    assert _n == _n2 and abs((_b / _a - 1) * 100 - _p) < 1.0, (_n, _p, _a, _b)
BAR_SC1_BWD = (1935.7, 1936.0)                # 反向窗口里小核 1 的忙时：一点没少
BAR_LAYER = (79.7, 70.3)                      # 反向每层（ms）
BAR_BWD_CUT_PCT = 12
BAR_SC1_DIFF_PCT = 0.02                       # 反向窗口里小核 1 的忙时：加屏障前后只差 0.02%（正文给了绝对值；半层 39 层本来就公开）
BAR_LAYER_CUT_PCT = 11.8                      # 反向每层短了约一成
BAR_BRACKET = (801, 1261)                     # 反向循环里，每条小核通信「放行到完成」之间夹的计算，合计
BAR_EMPTY = (18, 1)                           # 括号里一个计算都没有的条数
BAR_HOIST_GIB = 7.125                         # 被提前到前向之前、一直活到优化器段的那块数据
BAR_LIVE_GIB = (48.26, 42.23)                 # 反向循环之前产出、之后才用的数据合计
BAR_MEM_SAVED = 3.0                           # 正常步峰值显存少约 3 GiB
ICI1_S = 5.059                                # 反例：限制同时在飞的通信数（在加屏障 ＋ 卸载那一格 4.882 上），+3.6%
ICI1_BASE = 4.882
ICI1_BRACKET = (1261, 620)
# 一颗融合核：核本身省、调度亏
FUSE_CTL, FUSE_S = 5.313, 5.420
FUSE_PCT = (FUSE_S / FUSE_CTL - 1) * 100
assert abs(FUSE_PCT - 2.0) < 0.05
FUSE_SAVE_MS = 183                            # 本体 −84.7、相邻融合约 −70、零散约 −28
FUSE_INSTR = (42, 1)                          # 那条梯度规约「放行到完成」之间夹的指令：原来 42 条（含注意力反向核），开核以后 1 条
FUSE_WAIT_RATIO = 1.58                         # 那条规约每层的等待：开核后是原来的 1.58 倍
FUSE_LAYER_WAIT = (10.1, 16.0)                # 每层等待（ms）
FUSE_BWD_MS, FUSE_FWD_MS, FUSE_AR_MS = 217, 55, 28   # 各层合计多露 / 前向一条收集 / 同步 all-reduce（ms）
FUSE_NET_MS = 107                                 # 5.420 − 5.313（分项 217＋55＋28−183＝117，差在拆账误差）
FUSE_OTHER_PCT = -0.2                         # 另一种截层上这颗核：误差内
# 两件小的
WO_CTL, WO_S = 5.311, 5.120
WO_STACK = (4.418, 4.256)
WO_MEM_GIB, WO_FULL_GIB, MEM_LIMIT_GIB = 1.70, 96.67, 94.74
A2A_TC_MS, A2A_WAIT_MS, A2A_SC_MS = 347.6, 187, 361
WO_STACK_0, WO_STACK_1 = WO_STACK


# ── 第七节：编译器与运行库 ───────────────────────────────────────────
# 一份参照配方的复现：离线编译机是 CPU 时一颗自定义核退化成解释循环
INTERP_ITERS = 96
# 只换软件镜像：1.3464 → 1.5166 s（NEWLIB_*）；profile 里一步 1329.4 → 1499.5 ms
NEWLIB_DEV = (1329.4, 1499.5)
SCK_PER_CALL = (1.68, 5.39)        # 那颗小核上的核每次执行（ms）
SCK_TCWAIT = (22.0, 132.2)         # 主核等它做完（ms/步）
# 版本二分：同一颗核离线单独编译，热循环每个向量乘摊到几条指令包
# 默认行为变了：all-to-all
A2A_FORCE_GIB = 8.1                # 新版本上强行交给小核，峰值多 8.1 GiB
A2A_BAR_SAVED_GIB = 2.0            # 优化器前加屏障以后全交给小核：90.60 → 88.61 GiB，省约 2 GiB（只加屏障那格是省 3.0）
# 看产物：两个名字、一个机制
TWIN_GIB = 90.57
TWIN_S = 5.120
# 离线窗口必要不充分（同项目另一个较小的模型）
WIN_BETTER_PCT, WIN_SAME_PCT = +0.8, -5.5


# ── 第八节：收尾 ─────────────────────────────────────────────────────
FINAL_CTL, FINAL_S = 5.311, 4.147            # 对照 → 目前最好（另一个作业，第 5–9 步；待复测入账）
FINAL_PCT = (1 - FINAL_S / FINAL_CTL) * 100
assert abs(FINAL_PCT - 21.9) < 0.05
FINAL_MFU = 14.05                             # 有效 MFU（旧口径，未用于正文）
FINAL_MFU_T = "%.1f%%" % FINAL_MFU


# ── 2026-11-21 晚补：换一份数据（长文：八成多的行是一整篇长文） ──────────────
LONG_CTL = (5.311, 10.98, 5.553, 17.83)      # 同一配置：短文对照 步时/有效 MFU → 长文 步时/有效 MFU
LONG_STEP_PCT = (LONG_CTL[2] / LONG_CTL[0] - 1) * 100
assert abs(LONG_STEP_PCT - 4.6) < 0.05
LONG_EXTRA_MS, LONG_EXTRA_ATTN_MS, LONG_CHAIN_LESS_MS = 748, 743, 110   # 长文比短文多的设备步；其中落在注意力两颗核上的；专家权重链露出少的
# 三把刀在两份数据上（各自同作业对照，步时 秒）
FLIP = [("iHC 融合核", (5.313, 5.420), (4.788, 4.735)),
        ("收集限 2 条＋token 和专家权重分到两颗小核", (4.415, 4.280), (4.839, 4.804)),   # 短文：第六节同作业读数（两项一起开）；长文：跨作业，只看方向
        ("片上暂存上限放到 64 MiB", None, (4.787, 4.678))]
FLIP_PCT = [(n, (s[1] / s[0] - 1) * 100 if s else -0.4, (l[1] / l[0] - 1) * 100) for n, s, l in FLIP]
assert [round(a, 1) for _n, a, _b in FLIP_PCT] == [2.0, -3.1, -0.4], FLIP_PCT
assert [round(b, 1) for _n, _a, b in FLIP_PCT] == [-1.1, -0.7, -2.3], FLIP_PCT
LONG_BEST_S, LONG_BEST_MFU = 4.657, 21.32    # 长文上三样叠起来的当前最好
# 片上暂存上限放到 64 MiB：整步按类拆账（同一颗芯片第 11 步，ms）
VMEM_STEP = (4728.9, 4613.2)
VMEM_ROWS = [("注意力两个 kernel", +9.2), ("编译器自己的矩阵乘融合", -67.2), ("优化器的同步集合等待", -38.7),
             ("MoE 的同步集合等待", -30.4), ("其余各类合计", None)]
VMEM_OTHER = round((VMEM_STEP[1] - VMEM_STEP[0]) - sum(v for _n, v in VMEM_ROWS if v is not None), 1)
assert abs(VMEM_OTHER - 11.4) < 0.05, VMEM_OTHER
VMEM_PRED_ATTN_PCT = 0.25                     # 离线指令数模型预测注意力核本身对整步的收益
# 离线指令数模型：预测单颗核 vs 上卡整步
PRED_VS_REAL = [("反向块 q 改 2048", -3.5, (4.672, 4.966)), ("反向块 q 2048、kv 4096", -3.7, (4.678, 5.544))]
assert [round((b / a - 1) * 100, 1) for _n, _p, (a, b) in PRED_VS_REAL] == [6.3, 18.5]
# 数据加载 worker（一个约 2 秒一步的短截层配置）
DL_W1 = (2.037, 2.044); DL_W4 = (1.374, 1.133); DL_WAIT_MS = 636   # 9 层的倒序阶梯配置；那台主机每步等数据 636 ms
LONG_CTL_1, LONG_CTL_3 = LONG_CTL[1], LONG_CTL[3]
PAIR_FRAC_SHORT, PAIR_FRAC_LONG = 0.057, 0.971   # 注意力有效配对占满因果的比例：短文 / 长文（数据重放）
STACK_SAVE_MS, STACK_RS_MS, STACK_AR_MS, STACK_NET_MS = 156, 121, 82, 25   # 长文、暂存上限之上再叠融合核（连同一项布局改动）：最忙芯片 profile 的省的计算 / 露出规约 / 同步 AR / 净省；整步 4.672 → 4.657 s
assert STACK_SAVE_MS == 81 + 40 + 22 + 13
PRED_OK = (-12.4, -10.0)                     # 只改计算、不改搬运的一次核改动：预测前向 / 单芯片真机前向（9.12 → 8.21 ms）
assert abs((8.21 / 9.12 - 1) * 100 - PRED_OK[1]) < 0.1
DKV_EFF_WRONG, DKV_EFF_RIGHT = 33, 72          # 注意力反向核效率：漏数一半 FLOP 时 / 按 5 个矩阵乘数对以后（% 峰值）


# ── 2026-11-22 补：第八节（长文）两条新线、第九节（准入）────────────────────────
# ⛔ 口径同上：数只写在这里；原始出处（哪个作业、哪份 profile、哪份编译产物）记在作者的私有出处台账。

# 8.2 优化器里白搬的字节（Muon）：长文数据、64 片 v7x、半层底座，对照 ＝ 长文上开了片上暂存上限的那一格
# 每个专家叶子（gate、up、down 三块之一）每步在优化器段的大 all-to-all（离线编译产物逐条追操作数）。
# 讲法用「份」：一块的 BF16 动量算 1 份，FP32 主权重同形状、是 2 份；绝对值（64 片、每设备）也给（11-22 起芯片数可写）
MU_MOM_U, MU_PARAM_U = 1, 2
MU_MOM_GIB, MU_PARAM_GIB = 1.78, 3.56            # 一块：BF16 动量 / FP32 主权重（每设备，离线编译产物）
MU_LEAF_BEFORE_GIB = MU_MOM_GIB + 2 * MU_PARAM_GIB   # 8.9
MU_LEAF_DESIGN_GIB = 2 * MU_MOM_GIB                  # 3.56
MU_STEP_BEFORE_GIB, MU_STEP_DESIGN_GIB = 3 * MU_LEAF_BEFORE_GIB, 3 * MU_LEAF_DESIGN_GIB   # 26.7 / 10.7
assert abs(MU_LEAF_BEFORE_GIB - 8.9) < 1e-9 and abs(MU_STEP_BEFORE_GIB - 26.7) < 1e-9 and abs(MU_STEP_BEFORE_GIB - MU_STEP_DESIGN_GIB - 16.0) < 0.05
MU_SC_MS = (20.5, 41.0)                          # 小核上每条：BF16 动量那条 / FP32 主权重那条（ms）
MU_A2A_MS = 307.5                                # 三块九条合计的小核耗时（ms）
assert abs(3 * (MU_SC_MS[0] + 2 * MU_SC_MS[1]) - MU_A2A_MS) < 0.05
MU_A2A_STATIC = (29.59, 12.52)                   # 整步 all-to-all 字节（GiB／设备）：修前 / 正式修法后
MU_F32_A2A = (22.93, 0.0)                        # 其中 FP32 的（38 条，含专家以外的权重）
MU_F32_AG = (18.19, 0.53)                        # 整步 FP32 all-gather（GiB）
MU_GATE_AG_GIB = 23                              # 按头切开的那几类叶子原来「全收再切」搬 FP32，合计约 23 GiB（项目报告：整步 all-gather 77.66 → 54.73 GiB，少 22.93；早先记的「约 21」是旧数）
MU_MEM = (89.17, 81.89)                          # 半层正常步峰值显存（GiB）
assert abs((1 - MU_MEM[1] / MU_MEM[0]) * 100 - 8.2) < 0.1
MU_LEAVES = 3
MU_LEAF_BEFORE = MU_MOM_U + 2 * MU_PARAM_U       # 动量过去 ＋ 主权重过去 ＋ 新主权重回来 ＝ 5 份
MU_LEAF_DESIGN = 2 * MU_MOM_U                    # 按设计：BF16 动量过去、BF16 结果回来 ＝ 2 份
MU_RATIO = MU_LEAF_BEFORE / MU_LEAF_DESIGN       # 2.5 倍
assert (MU_LEAF_BEFORE, MU_LEAF_DESIGN, MU_RATIO) == (5, 2, 2.5)
MU_SC_FP32_X = 2                                 # 小核上一条 FP32 的 all-to-all 耗时约是 BF16 那条的 2 倍（只给比值：毫秒和链路速度一凑就是每块的字节）
MU_A2A_WAIT_MS = 148.6                           # 专家那一组里主核停着等这几条 all-to-all 的毫秒（profile 第 11 步）
MU_SEG_MS = 742.3                                # 优化器段（视觉塔反向结束到步尾）
# 修好以后（结果先放回参数自己的切法、再加到 FP32 主权重上）：离线编译产物整步统计，只给比例
MU_A2A_LEFT_PCT = 42                             # 整步 all-to-all 字节剩原来的约 42%（FP32 的 all-to-all 全没了）
MU_F32_AG_CUT_PCT = 97                           # 整步 FP32 all-gather 少了约 97%（另一类按头切开的叶子原来用「全收再切」搬 FP32，一并去掉）
MU_MEM_CUT_PCT = 8                               # 正常步峰值显存少约 8%
MU_CTL, MU_S = 4.673, 4.377                      # 同一作业两格，第 5–9 步
MU_PCT = (1 - MU_S / MU_CTL) * 100
assert abs(MU_PCT - 6.3) < 0.05, MU_PCT
MU_D2 = 5e-4                                     # 正式修法从第 2 步起 loss 差约 5e-4（第 0、1 步逐位相同）

# 8.3 省了计算，收集露出来：同一颗 iHC 融合核，长文，对照已把注意力输出投影存下来、反向少重算一步
IH_CTL, IH_S = 4.351, 4.692                      # 对照（三个作业 4.347 / 4.347 / 4.351）→ 加融合核，第 13–20 步
IH_PCT = (IH_S / IH_CTL - 1) * 100
assert abs(IH_PCT - 7.8) < 0.05, IH_PCT
IH_CTL2, IH_S2 = 4.421, 4.768                    # 换一个底座（不开另一个转置开关）重测
assert abs((IH_S2 / IH_CTL2 - 1) * 100 - 7.8) < 0.05
IH_DEV = (4258, 4606)                            # profile 里的设备一步（ms）
IH_COMPUTE_SAVED = 190                           # 主核计算少了约（ms）
IH_WIN_MS = ((7.2, 9.0, 15.2), (0.4, 0.7, 0.7))  # 重算段里 gate / up / down 三条收集「放行到完成」之间夹的主核计算（各层中位，ms）
IH_EXPOSE_EACH = (3.6, 3.9)                      # 加核以后每条露出（ms）
IH_AG_EXPOSED = (64, 560)                        # 专家权重收集的露出（ms/步，一颗芯片的一个主核）
IH_AG_EXPOSED_0, IH_AG_EXPOSED_1 = IH_AG_EXPOSED
IH_WIN_KERN = ((4, 5, 6), (1, 2, 3), (2, 3, 5))  # 窗口里夹的核：对照 / 加融合核 / 再把收集的延迟估计调大一倍（编译产物指令顺序）
IH_KNOB = (4.693, 4.630)                         # 融合核那一格（另带一项小改动）→ 再调大延迟估计
IH_KNOB_GAP = round((IH_KNOB[0] - IH_CTL) * 1000)            # 342：要救的
IH_KNOB_BACK = round((IH_KNOB[0] - IH_KNOB[1]) * 1000)       # 63：救回的
assert IH_KNOB_GAP == 342 and IH_KNOB_BACK == 63 and abs(IH_KNOB_BACK / IH_KNOB_GAP - 1 / 6) < 0.02

# 9.5 Pallas 核报的耗时估计，决定括号里填不填计算（定稿之后的一组实验；30 步，取第 13–20 步）
#   对照 ＝ 定稿再叠一项路由的小改动（不在编年史里）；八格都叠在它上面，各跑在不同的常驻机器上（跨机噪声约 0.4%）。
#   出处：作者私有调优记录 §15.2（核对表）、§15.3（调度导出）、§15.5（上卡八格）、§15.5b（两道轻检查）。
CE_CELLS = [   # (键, 改了什么, 实测步时 s, 调度器自己估的整步 ms；None ＝ 没导出)
    ("ctl", "对照", 4.088, 5167),
    ("cal", "专家矩阵乘、注意力核的估计按实测校准", 4.474, 3965),
    ("agm", "小核收集的延迟估计按实测调短", 4.325, 5053),
    ("calagm", "两样一起校准", 4.337, 3870),
    ("fk", "换上融合核（核报耗时）", 4.522, 5024),
    ("fkm", "融合核，报的耗时按实测调准", 4.522, 5050),
    ("fk0", "融合核，不报耗时", 3.931, 4986),
    ("calfk0", "融合核不报耗时 ＋ 同样校准", 4.283, None),
]
CE = {k: (s, e) for k, _n, s, e in CE_CELLS}
CE_CTL = CE["ctl"][0]
CE_PCT = {k: (s / CE_CTL - 1) * 100 for k, (s, _e) in CE.items()}
for _k, _p in (("cal", 9.4), ("agm", 5.8), ("calagm", 6.1), ("fk", 10.6), ("fkm", 10.6), ("fk0", -3.8), ("calfk0", 4.8)):
    assert abs(CE_PCT[_k] - _p) < 0.05, (_k, CE_PCT[_k])
CE_IHC_T, CE_IHC0_T, CE_CTL_T = "%.3f" % CE["fk"][0], "%.3f" % CE["fk0"][0], "%.3f" % CE_CTL
CE_SCHED_CTL, CE_SCHED_CAL = CE["ctl"][1], CE["cal"][1]          # 5167 → 3965：校准以后调度器自己估的整步跟实测（约 4.0–4.1 秒）对上了
assert CE_SCHED_CTL / (CE_CTL * 1000) > 1.25 and abs(CE_SCHED_CAL / (CE_CTL * 1000) - 1) < 0.04
# 拼好的 gate/up 那条专家权重收集，每步露出（ms，profile 第 11 步一颗芯片一个主核，按名字合计）：
#   对照取同配置另一作业的 profile（41.5）；去掉估计那格只知道「不在露出前列、不到 14」。
CE_AG_EXPOSED = (41.5, 290.5, 14)
CE_WO_EXPOSED = (85.4, 150.8, 77.4)                               # down 那条（对照 / 融合核报耗时 / 不报耗时）
# 调度器自己的时间线（调度导出，单位 ms，全是它的估计）：反向一层里两条专家权重收集「放行 → 完成」窗长 / 窗里排进的计算
CE_WIN = {"ctl": ((26.1, 10.4), (15.0, 15.0)), "fk": ((26.2, 0.48), (10.2, 0.66)),
          "fkm": ((26.0, 0.55), (10.1, 0.77)), "fk0": ((34.8, 11.9), (23.7, 17.0))}
CE_WASTED = {"ctl": 5.8, "fk": 21.8, "fkm": 21.6, "fk0": 4.2, "cal": 13.3, "agm": 2.8, "calagm": 2.4}   # 调度器自己记的空等（反向一层，ms）
CE_FILL_BACK = CE_WIN["fk0"][0][1]                               # 11.9：去掉估计后，gate/up 那条括号里重新排进的计算
assert round(CE_FILL_BACK) == 12
CE_IHC_BUSY_MED = 0.65                                            # 实测：融合核报耗时那格，gate/up 括号里主核真在干活的时间（各层中位，ms）
CE_CTL_BUSY = (6.7, 7.0)                                          # 实测：对照里同一个括号里主核真在干活（ms）
# 核对表：调度器按核报的数换算出的时长 ÷ 实测（每个主核、单次），实测取对照那格 profile；融合核的实测来自同形状的另一格
CE_RATIO_ROWS = [  # (组, 名字, 调度器估 ms, 实测 ms)
    ("gmm", "专家矩阵乘 ①", 6.62, 2.71), ("gmm", "专家矩阵乘 ②", 6.62, 2.62), ("gmm", "专家矩阵乘 ③", 3.31, 1.37),
    ("gmm", "专家矩阵乘 ④", 3.31, 1.32), ("gmm", "专家权重梯度 ①", 6.62, 2.86), ("gmm", "专家权重梯度 ②", 3.31, 1.15),
    ("attn", "注意力前向（主干）", 8.83, 3.55), ("attn", "注意力反向（主干）", 11.73, 5.31),
    ("vit", "注意力前向（视觉塔）", 0.28, 0.82), ("vit", "注意力反向（视觉塔）", 0.69, 1.47),
    ("fk", "融合核 ①", 0.068, 0.135), ("fk", "融合核 ②", 0.123, 0.166), ("fk", "融合核 ③", 0.082, 0.156), ("fk", "融合核 ④", 0.178, 0.240),
    ("ag", "小核上的专家权重收集", 16.2, 8.2),   # 调度器用的边延迟 16.2 ms（导出里约 26 ms 是放行到完成的距离）
]
CE_RATIO = {}
for _g, _n, _e, _m in CE_RATIO_ROWS:
    CE_RATIO.setdefault(_g, []).append(_e / _m)
CE_RANGE = {g: (min(v), max(v)) for g, v in CE_RATIO.items()}
assert 2.3 < CE_RANGE["gmm"][0] and CE_RANGE["gmm"][1] < 2.9, CE_RANGE["gmm"]
assert 2.2 < CE_RANGE["attn"][0] and CE_RANGE["attn"][1] < 2.5, CE_RANGE["attn"]
assert 0.5 < CE_RANGE["fk"][0] and CE_RANGE["fk"][1] < 0.75, CE_RANGE["fk"]
assert 1.9 < CE_RANGE["ag"][0] < 2.1
CE_IHC_EST_MS = (0.068, 0.178)                                    # 融合核四颗各报的耗时换算成时长（ms）：很小
CE_NOEST_KERNELS = 3                                              # 对照里本来就不报耗时的核（token 收发两颗、注意力反向清零一颗），实测各 0.3–0.6 ms
CE_LOSS_IHC_VS_CTL = 9.7e-5                                       # 融合核本身对原写法：30 步 loss 最大相对差（核的累加顺序不同）

# 9.5 续：层调度器的配对规则与「门槛」扫描（定稿之后；出处：作者私有《Pallas 核成本估计与通信重叠：通用做法》§1、§3、§5，
#   以及成本估计线的门槛扫描排名表（4 层 64／128 片拓扑、39 层复核）。数值是客观判据的整步预测，不是上卡读数；
#   128 片拓扑那条用的是 64 片 profile 的通信时长表：形状可信，绝对值不可信）
#   读法：所有核照实填耗时估计（acc），小核收集的延迟估计 ×0.32（16.2 ms × 0.32 ≈ 5.2，比实测 8.2 还短；物理值是 0.5）；横轴 ＝ Pallas 核入选候选的门槛（ms，按估计时长）；
#   "def" ＝ 默认门槛（极低，约 1 µs，带估计的核几乎都能入选）。v4 ＝ 现在的推荐配置（融合核不报、其余照旧、延迟估计不调）。
CE_TH_MS = ["def", 0.2, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10]
CE_TH64 = [3336.8, 3084.9, 3095.4, 2997.6, 2988.5, 2881.2, 2881.2, 2708.7, 2819.2, 2945.2, 2945.2, 2945.2]
CE_TH128 = [3343.8, 3071.8, 3103.9, 3006.0, 2997.9, 2892.7, 2892.7, 2696.4, 2804.4, 2935.5, 2935.5, 2935.5]
CE_TH_V4 = (2922.2, 2915.4)                      # v4 的整步预测（64 片 / 128 片拓扑）
assert min(CE_TH64) == CE_TH64[CE_TH_MS.index(3)] and min(CE_TH128) == CE_TH128[CE_TH_MS.index(3)]   # 3 ms 两条都最好
assert CE_TH64[-1] == CE_TH64[-3] and CE_TH128[-1] == CE_TH128[-3]                                   # 6 ms 以上不变：没有锚点
assert abs(CE_TH64[-1] / CE_TH_V4[0] - 1) < 0.01 and abs(CE_TH128[-1] / CE_TH_V4[1] - 1) < 0.01        # 退回 v4 的水平（差 1% 以内）
assert abs(CE_TH64[3] - CE_TH64[4]) < 10 and abs(CE_TH128[3] - CE_TH128[4]) < 10                     # 0.75–1 ms 平台
CE_TH_BEST = (CE_TH64[7], CE_TH128[7])           # 2708.7 / 2696.4
CE_AG_MULT = 0.32                                # 小核收集延迟估计的校准倍数（调度器估 16.2 ms，物理上乘 0.5 得 8.1、对上实测约 8.2；0.32 是判据扫出来更好的值）
assert abs(16.2 * 0.5 - 8.1) < 0.01
CE_TH_GMM_MS = (1.4, 2.7)                        # 照实填以后，专家矩阵乘、专家权重梯度那几颗核的估计时长范围（被 3 ms 门槛挡在外面）
# 上卡（作者私有调优记录（耗时估计专题与上卡确认）；同一台常驻机器复测，30 步取第 13–20 步）
CE_TH_ONCARD = 3.868                             # 照实填 ＋ 门槛 3 ms ＋ 延迟估计 ×0.32
CE_TH_ONCARD_CTL = 3.907                         # 同一台机器上的对照（推荐配置，已叠编译线后两刀）
CE_TH_PCT = (CE_TH_ONCARD / CE_TH_ONCARD_CTL - 1) * 100
assert abs(CE_TH_PCT + 1.0) < 0.05, CE_TH_PCT
CE_TH_PRED_PCT = -6.3                            # 判据（39 层）预测的是 −6.3%
CE_TH_4MS = (4.007, 2.5)                         # 门槛 4 ms 那格：4.007 s，+2.5%
CE_TH_WAIT = (1013, 1003)                        # 每步主核停在通信完成点上的等待合计（ms）：几乎没变
CE_TH_RS_LESS, CE_TH_AG_MORE = 254, 290          # 反向上下文并行那条规约少露 254 ms；gate/up 专家收集多露约 290 ms（9 → 299）
CE_TH_FIFO = {"v4": (310, 317), "3ms": (621, 599)}   # 多核集合通信也放进车道的判据：专家收集露出 预测 / 实测（ms）
CE_TH_MEM128 = 90.69                             # 128 片正常步（GiB），放得下
CE_TH_BITWISE = True
assert 3.5 < CE_TH_ONCARD < 4.3
# 客观判据对八格的校验（gate/up 那条收集的每步露出，预测 / 实测，ms）；绝对值偏低约 15%，只用来排名
CE_SIM_AG = {"ctl": (42.6, 41.5), "fk": (280, 290.5), "fk0": (3.4, 14)}
CE_SIM_LOW_PCT = 15
CE_L4_S = 70                                     # 4 层模型（1 稠密 ＋ 3 MoE，视觉塔 2 层）编一格约 70 秒（39 层要 15–25 分钟）；反向层体的搭档跟 39 层完全相同
CE_L39 = {"3ms032": 3163, "4ms032": 3201, "3ms1": 3220, "v4": 3375, "1ms": 3431}   # 39 层复核（64 片拓扑）：排序和 4 层一致
assert CE_L39["3ms032"] == min(CE_L39.values()) and CE_L39["v4"] > CE_L39["3ms032"]
# 每格反向专家权重收集的搭档（最终编译产物里的调度分组）：
CE_ANCHOR = {"ctl": "矩阵乘", "fk0": "矩阵乘", "fk": "融合核", "fkm": "融合核", "cal": "token 搬运核 ＋ 小的矩阵乘",
             "th_def": "融合核", "th_0.5": "token 搬运核 ＋ 矩阵乘", "th_1": "矩阵乘（跟推荐配置相同）", "th_3": "没有搭档"}
CE_CAL_EXTRA_MS = 234                            # 客观判据：cal 的预计露出比对照多 234 ms

# 9.6 编译时间（出处：作者私有《离线编译（AOT）提速》§1、§2、§3、§4；独占一台 192 vCPU 的编译机，两进程口径从第 1 步起）
AOT_STEPS = [  # (第几刀, 白话, 半层一格 s, 128 片一格 s, 优化前指令数 半层 / 128 片（k 条）)
    (0, "原样：两个程序一个接一个编", 647, 1522, (86.8, 143.4)),
    (1, "两个程序分两个进程同时编（不改模型代码）", 361, 898, (86.8, 143.4)),
    (2, "牛顿迭代的 5 步改成 JAX 循环", 277, 643, (64.7, 105.1)),
    (3, "同形状的参数叠起来批量正交化", 268, 614, (61.2, 98.0)),
    (4, "视觉塔改成 scan", 154, 153, (33.1, 33.6)),
]
AOT_HALF0, AOT_FULL0 = AOT_STEPS[0][2], AOT_STEPS[0][3]
AOT_HALF1, AOT_FULL1 = AOT_STEPS[-1][2], AOT_STEPS[-1][3]
assert round(AOT_FULL0 / 60) == 25 and abs(AOT_FULL1 / 60 - 2.5) < 0.1          # 「从 25 分钟到两分半」：128 片一格
AOT_X_HALF, AOT_X_FULL = AOT_HALF0 / AOT_HALF1, AOT_FULL0 / AOT_FULL1
assert abs(AOT_X_HALF - 4.2) < 0.05 and abs(AOT_X_FULL - 9.9) < 0.05
AOT_CROWD_MIN = (33, 39)                         # 原来在编译机上挤着编，128 片一格要 33–39 分钟
AOT_XLA_PCT = 89                                 # 半层一格 89% 的时间在 XLA 编译里
AOT_ENTRY_K = (61.0, 109.8)                      # 循环外最大那个计算的指令数（k 条，半层 / 128 片，优化前）
AOT_OPT_PCT = 80                                 # 其中优化器约占 80%（牛顿迭代 62% / 59%，其余 20% / 18%）
AOT_NS_CALLS, AOT_NS_VIT = 174, 107              # 半层一个程序里正交化被调用 174 次，约 107 次是视觉塔的单矩阵
AOT_DIAG = (("优化器换成 AdamW（只为诊断）", -41), ("视觉塔 20 层减到 10 层（只为诊断）", -28))
AOT_MEM_HALF = (80.50, 84.39)                    # 视觉塔 scan 叠在推荐配置上：半层正常步 heap（GiB）
AOT_MEM_128 = (88.57, 89.53)                     # 128 片正常步（GiB），上限 94.74、留 1.5 余量以内
assert abs((AOT_MEM_HALF[1] - AOT_MEM_HALF[0]) - 3.9) < 0.05 and AOT_MEM_128[1] < 94.74 - 1.5
AOT_MEM_COPY_GIB = 1.78                          # 原因：三份 BF16 专家权重副本（每份 1.78 GiB）的存活区间跨过了 loss 段
AOT_NS_ROUND = (5485, 5119)                      # 牛顿迭代里 FP32→BF16 舍入（按执行次数）：展开 → 循环
AOT_NS_ROUND_T = "%d → %d" % AOT_NS_ROUND
AOT_MEM_HALF_T = "%.2f → %.2f" % AOT_MEM_HALF
AOT_MEM_128_T = "%.2f → %.2f" % AOT_MEM_128
# ⏳ 上卡（同作业 30 步）：最终候选的步时与逐位结果还没出，出数后填
# 上卡（作者私有调优记录（编译提速上卡）；同作业 30 步，第 13–20 步）
AOT_ONCARD_CTL = 3.926                           # 对照（推荐配置，同一代码包）步时 s
AOT_ONCARD_FINAL = 3.907                         # 最终候选（同形参数批量 ＋ 视觉塔 scan）步时 s，−0.5%（在常驻机器之间约 0.5% 的噪声带边上）
AOT_ONCARD_BITWISE = False                       # 不逐位：30 步 loss 差在执行噪声量级（单步最大 8.4e-5）
AOT_300_VS_V4 = -9.0e-6                          # 300 步 lm loss 逐步相对差带符号平均，对推荐配置
AOT_ROUND_SITES = 3                              # 舍入扫描有增删的 3 处：视觉塔 GELU 反向 1 处、正交化 2 处；按先例接受
AOT_FINAL_MEM = (84.98, 91.29)                   # 最终候选的正常步 heap（GiB）：半层 / 128 片（推荐配置 80.50 / 88.57）
AOT_FINAL_COMPILE = (183, 181)                   # 最终候选（只开同形批量 ＋ 视觉塔 scan，两进程）编一格的秒数：半层 / 128 片（作者私有记录，推荐组合定稿条目）
AOT_C1 = (3.928, 4.016, 72)                      # 第 1 刀单开上卡（同作业 30 步）：对照 3.928 → 4.016 s，优化器里的收集多露出约 72 ms；所以最终候选不开这一刀
assert abs((AOT_C1[1] / AOT_C1[0] - 1) * 100 - 2.2) < 0.05
assert abs((AOT_ONCARD_FINAL / AOT_ONCARD_CTL - 1) * 100 + 0.5) < 0.05
assert AOT_FINAL_MEM[1] < 94.74 - 1.5
AOT_FINAL_MEM_T = "%.2f → %.2f" % (AOT_MEM_HALF[0], AOT_FINAL_MEM[0])
AOT_FINAL_MEM128_T = "%.2f → %.2f" % (AOT_MEM_128[0], AOT_FINAL_MEM[1])

# 第九节 准入
# 9.1 竞争：开关 × 次数。(格, 次数, 坏的次数)
RACE_NAN = [("原样", 3, 3), ("加一行日志（只改调度）", 3, 0), ("all-to-all 强制异步", 3, 3), ("关掉分片预取", 3, 3),
            ("DMA 并发限成 1 路", 3, 3), ("优化器的 all-to-all 交给小核", 3, 0), ("强制异步 ＋ 交给小核", 3, 0)]
RACE_DET = [("对照", 10, 0), ("换专家权重的切法", 17, 0), ("换切法，去掉那两个 all-to-all 开关", 9, 3),
            ("对照 ＋ 一个转置开关", 12, 1), ("换切法 ＋ 同一个转置开关", 18, 4)]
RACE_STEPS = 30
RACE_FIRST_DIV = 9                                # 对照 ＋ 转置开关那 1 次从第 9 步分叉
# 9.2 第 0 步：初始化
INIT_RBG = (13.001839, 13.006385)                # 按切分生成的随机数：对照 / 换切法，第 0 步 loss
INIT_RBG_D = 0.0045
assert abs(INIT_RBG[1] - INIT_RBG[0] - INIT_RBG_D) < 1e-4
INIT_TF = 13.004524                              # 与切分无关的随机数：两边第 0 步 loss 逐位相同（第 1 步也相同）
# 9.3 强制舍入：两边都开以后再扫被省掉的舍入
FR_EXTRA = 11                                    # 换切法那一边，优化器里多出的被省掉的舍入（强制舍入漏覆盖的一处：正交化输入转 BF16；补上以后两边差 0 处）
FR_BASE_ELIDED, FR_A_ELIDED = 6, 11              # 不开强制舍入时：对照 6 处（在正交化内部）、换切法 11 处（在正交化输出）
FR_STEP_OFF, FR_STEP_ON = (4.423, 4.432), (4.413, 4.407)   # 强制舍入关 / 开，各 2 份（同作业，第 5–9 步）
# 正文落地的写法（show() 只保留三位小数，这几个要原样写）
MU_D2_T = "5e-4"
INIT_RBG_0, INIT_RBG_1, INIT_RBG_D_T, INIT_TF_T = "13.001839", "13.006385", "0.0045", "13.004524"
assert float(INIT_RBG_0) == INIT_RBG[0] and float(INIT_RBG_1) == INIT_RBG[1] and float(INIT_TF_T) == INIT_TF
assert float(MU_D2_T) == MU_D2
FR_OFF_T = "%.3f／%.3f" % FR_STEP_OFF
FR_ON_T = "%.3f／%.3f" % FR_STEP_ON


# ══ 2026-11-22 第二轮：优化编年史 ═══════════════════════════════════════════
# 前半程：64 片 v7x、20 层底座，站 0–13。(站, 改动的白话, 步时 s, 有效 MFU %, 这一步 %, 瓶颈类别)
# 瓶颈类别：bytes＝通信字节；sched＝排法与优化器；scq＝小核队列；data＝数据与口径
# 前 7 站（站 0–6）是第 20–35 步均值，站 7 起第 5–9 步均值；站 10 换了数据，有效 MFU 分子变了，不能和上面逐行比
FRONT = [   # 站号照作者私有编年史总表
    (0, "原样跑：专家按 FSDP 切", 12.743, 2.30, None, "bytes"),
    (1, "换切法：权重只收八分之一，其余挪 token", 6.951, 4.21, -45.4, "bytes"),
    (2, "搬来已上线的注意力配置（少重算、块更大）", 4.948, 5.92, -29.0, "sched"),
    (3, "换新版的专家矩阵乘 kernel", 4.601, 6.36, -7.0, "sched"),
    (4, "专家权重收集流水化", 4.260, 6.87, -7.5, "sched"),
    (5, "注意力的通信改成收压缩后的中间量", 4.101, 7.14, -3.7, "sched"),
    (6, "注意力里几次小矩阵乘并成一次", 4.021, 7.28, -2.0, "sched"),
    (7, "Muon 换切法只搬一段", 3.577, 7.87, -11.2, "sched"),
    (8, "注意力反向跳过空块", 3.496, 8.05, -2.2, "scq"),
    (9, "token 排序挪回主核", 3.100, 9.08, -11.3, "scq"),
    (10, "数据换成离线预打包", 3.031, 11.04, -2.4, "data"),
    (11, "MoE 缓冲只读写有效行", 2.946, 11.36, -2.9, "scq"),
    (12, "对照参照，重分小核的活 ＋ 缓冲 4 倍", 2.731, 12.25, -7.3, "sched"),
]
FRONT_BASE_S, FRONT_BASE_MFU = 12.743, 2.30
FRONT_END_S, FRONT_END_MFU = 2.731, 12.25
assert abs((1 - FRONT_END_S / FRONT_BASE_S) * 100 - 78.6) < 0.05
# 站 0 的诊断（基线 profile）
F0_WAIT_PCT = 59.3                               # 一步里主核等通信的占比
F0_LAYER_WAIT, F0_LAYER_GMM = 246.1, 63.3        # 反向一层：等通信 / 专家矩阵乘（ms）
F0_X = 6.6                                       # 站 0：每层每设备约 77.3 GB ÷ 186 GB/s ≈ 0.416 s，是这层专家矩阵乘 63.3 ms 的约 6.6 倍（本课推导）
assert abs(77.3 / 186 * 1000 / 63.3 - F0_X) < 0.05
F0_EXPERT_MS = 6811                              # 站 0 一步里主核等专家权重收发的毫秒
F0_GB = 77.3                                     # 每层每设备收发（推断：一层全部专家权重 19.3 GB × 收两次 ＋ FP32 梯度 38.7）
assert abs(MC_LAYER_EXPERT_GB * 2 + MC_LAYER_EXPERT_GB * 2 - F0_GB) < 0.1
F1_GB = 12                                       # 换按专家切以后每层每设备约 12 GB（专家 9.7 ＋ token 2.4，推断）
EXPERT_PER_DEV = MC_EXPERTS // 8                 # 按专家切（专家轴 8 份）：每 16 个设备一组合管 32 个专家，组内收齐后每设备手上 32 个
LAYER_EXPERT_GIB_DEV = EXPERT_PER_DEV * 3 * MC_HIDDEN * MC_EXPERT_FF * 2 / 2**30   # 一层收好的专家权重每设备（GiB）
assert abs(LAYER_EXPERT_GIB_DEV - 2.25) < 0.01, LAYER_EXPERT_GIB_DEV
KEEP_ALL_GIB = 81                                # 半层 38 个 MoE 层收好的专家权重都留到反向：约 81 GiB／设备（实测 8 层 17.06 GiB 折算每层约 2.13，× 38，推断；按形状算每层 2.25）
assert abs(17.06 / 8 * 38 - KEEP_ALL_GIB) < 0.5
F1_EXPERT_GB, F1_TOKEN_GB = 9.7, 2.4             # 换切法以后：专家字节 / 换来的 token 通信（推断）
F1_JOINT_PCT = -28.8                             # 只换更宽的路、不减字节的联合切
F3_ATTN_MS = (1975, 796)                         # 搬来那套注意力配置：注意力计算
# 站 5–8 的诊断（第一次录全一步）
F5_WAIT_PCT, F5_OPT_EXPOSED_MS = 44, 651         # 主核等通信仍占 44%；其中优化器露出 651 ms（基线 158）
F5_WIN_GMM = (0, 2)                              # 专家权重收集的窗口里夹的矩阵乘：流水化前 / 后
F8_OPT_SEG_MS, F8_A2A_MS = 906, 497              # 步尾优化器段；三组同步 all-to-all 合计
F8_OPT_AFTER_MS = (819, 340)                     # 优化器段：改前约 / 改后约
# 站 9–12 的诊断（小核队列）
F9_SC0_BUSY_MS, F9_SC0_PCT, F9_SC0_KERNEL_MS = 3424, 88, 1203   # 4.02 s 那格：小核 0 被占 / 占步长 / 其中是 kernel 不是通信
F9_TC_SAVED, F9_STEP_SAVED = 340, 78            # 注意力反向跳块：注意力核少算 / 步时只快（ms），同一对格，见 SIDE_EARLY
# 站 13 的诊断（和公开模型的参照对照）
F13_LAYER_WAIT = (20.5, 10.3)                    # 每层主核停等：本讲模型 / 参照（逐圈中位数，ms）
F13_WO_EXPOSE = 7.2                              # wo 梯度规约的完成点露出（ms，一圈）
F13_THREE = (-0.5, -1.0, -3.7, -4.6)             # 规约只钉一颗小核 / scatter-add 挪回主核 / wo 权重梯度提前 / 三项合开

# 换底座①：20 层底座 → 半层底座（39 层主干 ＋ 视觉塔 20 层 ＋ MTP 头，每个设备的负担跟 128 片全量一样）
SW1 = (2.731, 12.25, 5.476, 11.10)               # 同一份推荐配置：20 层底座 步时/有效 MFU → 半层底座 步时/有效 MFU（第 5–9 步，预打包数据）

# 第二段：半层底座、短文（滤掉超过 8K 的长文档），站 13–16；每站「对上一步」优先同作业对照
HALF = [
    (13, "数据滤掉长文档", 5.311, 10.98, -2.7, "data"),
    (14, "梯度改 BF16 ＋ 两条运行库开关", 4.413, 13.18, -16.9, "bytes"),
    (15, "优化器前加屏障、all-to-all 交给小核、MoE 分支输出不重算", 4.147, 14.03, -6.0, "sched"),
    (16, "token 和专家权重分到两颗小核、权重收集限 2 条", 4.049, 14.37, -2.4, "sched"),
]
HALF_START = 5.476                                # 衔接①之后的起点（同一推荐配置，半层底座，预打包数据）
F15_CTL = 4.410                                   # 站 15 的同作业对照（站 14 重编）
# 换底座②：短文 → 长文（同一配置；长文每行一篇长文，注意力有效配对占满因果 0.971，短文 0.057）
SW2 = (5.311, 10.98, 5.553, 17.83)               # 第 13 站那套配置：短文 → 长文
SW2B = (4.049, 14.37, 4.804, 20.73)              # 第 16 站那套配置：短文 → 长文（也就是第 17 站）
EFF_SHORT, EFF_LONG = 673.5, 1148.2              # 有效分子（TFLOP / 设备 / 步）
LONG = [
    (17, "短文上调好的那套开关", 4.804, 20.73, -13.5, "sched"),
    (18, "片上暂存上限放到 64 MiB", 4.678, 21.23, -2.3, "sched"),
    (19, "修掉优化器白搬 FP32 主权重（先上局部修法）", 4.337, 22.89, -7.3, "bytes"),
    (20, "注意力输出投影存下来、反向少重算一步", 4.251, 23.36, -2.1, "sched"),
    (21, "换成正式修法：结果钉回参数自己的切法", 4.225, 23.56, -0.8, "bytes"),
    (22, "注意力反向 kernel 不再为空块排空转的计算步", 4.192, 23.75, -0.8, "sched"),   # 夜里测试线新入表（换常驻复测 4.237 → 4.191，−1.1%）
    (23, "专家权重在层循环里逐层转 BF16（省约 3 GiB）", 4.178, 23.83, -0.3, "sched"),   # 三次读数 4.178 / 4.179 / 4.179
    (24, "专家两份权重先在 BF16 里拼好再收集", 4.094, 24.32, -1.9, "bytes"),   # 同作业对照 4.174；30 步逐位；复测 4.096
    (25, "精度修正：两处归一化恢复 32 位", 4.097, 24.30, 0.0, "num"),
    (26, "前向精度写法改回跟参考实现一致", 4.108, 24.23, 0.2, "num"),
    (27, "梯度四处精度写法改回参考实现（定稿）", 4.116, 24.18, 0.1, "num"),   # 同作业对照 4.110   # 同作业对照 4.099 / 4.104；三处里起作用的只有输出层以 FP32 输出那一处   # 步时持平（同作业关掉这两处 4.102 / 4.099）；loss 偏移 +6.8e-5 → −1.7e-5
]
LONG_START = 5.553
L18_CTL, L19_CTL, L20_CTL, L21_CTL, L22_CTL, L23_CTL, L24_CTL = 4.787, 4.677, 4.342, 4.259, 4.225, 4.190, 4.174    # 各站的同作业对照
S21_S, S21_MFU = 4.225, 23.56
S22_S, S22_MFU = 4.192, 23.75
S23_S, S23_MFU = 4.178, 23.83
S24_S, S24_MFU = 4.094, 24.32                    # 最快的一站：站 24
S25_S, S25_MFU = 4.097, 24.30                    # 站 25：站 24 ＋ 归一化恢复 32 位，步时持平
S26_S, S26_MFU = 4.108, 24.23                    # 站 26：前向精度写法改回跟参考实现一致（+0.2%）
END_S, END_MFU = 4.116, 24.18                    # 终点、长文推荐配置（定稿）：站 27（梯度四处精度写法也改回，+0.1%）
L27_CTL = 4.110                                  # 站 27 同作业对照（不带那四处）
LONG_START_SAMEJOB = 5.556                       # 长文起点在定稿那个作业里重测
LONG_CUM_PCT = (1 - END_S / LONG_START_SAMEJOB) * 100
assert abs(LONG_CUM_PCT - 25.9) < 0.05, LONG_CUM_PCT
RUN200_S, RUN200_MFU = 4.192, 23.71              # 定稿版 200 步长跑（第 5–199 步均值）：对外口径；0 次回放、0 丢 token
RUN200_BUF = 3.79                                # 长跑里所需缓冲倍数最大值（缓冲 4 倍）
# 20 层同底座、长文数据、同一个作业：四个里程碑（从生产配方原样起算的完整一条线）
MILE20 = [("生产配方原样（原始代码）", 12.914), ("第一段终点那套配置", 2.798), ("第二段终点那套配置", 2.511), ("长文推荐配置（定稿）", 2.228)]
MILE20_X = MILE20[0][1] / MILE20[-1][1]
assert abs(MILE20_X - 5.80) < 0.01, MILE20_X
MILE20_SEG = [round(MILE20[i][1] / MILE20[i + 1][1], 2) for i in range(3)]
assert MILE20_SEG == [4.62, 1.11, 1.13], MILE20_SEG
MILE20_X_T = "5.80"
MILE20_0, MILE20_1, MILE20_2, MILE20_3 = [v for _n, v in MILE20]
MILE20_SEG_0, MILE20_SEG_1, MILE20_SEG_2 = MILE20_SEG
# 首屏口径（负责人 11-22 20:24 定）：起点用 20 层长文上的原始代码 12.914 s；有效 MFU 4.17% 是推导值（作者私有报告的写法）：
#   原始代码自己不打有效 MFU，借用同一个作业里 v2（定稿）截到 20 层那一格的有效分子 —— 同一份数据、同一层数，每步的有效计算量相同：
#   有效分子 ＝ 24.16% × 2.228 s × 1155 TFLOP/s ≈ 621.7 TFLOP；4.17% ＝ 621.7 ÷ 12.914 ÷ 1155
MILE20_V2_MFU = 24.16                            # 同作业 v2 截到 20 层：2.228 s、有效 24.16%
HERO_EFF20_TF = MILE20_V2_MFU / 100 * MILE20[-1][1] * 1155
HERO_START_MFU = HERO_EFF20_TF / MILE20[0][1] / 1155 * 100
assert abs(HERO_EFF20_TF - 621.7) < 0.1 and abs(HERO_START_MFU - 4.17) < 0.005, (HERO_EFF20_TF, HERO_START_MFU)
HERO_EFF20_T = "%.1f" % HERO_EFF20_TF
# 标准口径（负责人 11-22 21:30 定）：按生产图像比例（约八分之一，图文同在一个文档里、不切段）的长图文数据。出处：作者私有调优记录「30 步三份数据同作业」与「20 层同底座起点」两条
STD_START_S, STD_EFF20_TF = 12.899, 633.7       # 20 层原始代码步时；同作业 v2 截到 20 层那格在这份数据上的有效分子（TFLOP / device / 步）
STD_START_MFU = STD_EFF20_TF / STD_START_S / 1155 * 100
assert abs(STD_START_MFU - 4.25) < 0.005, STD_START_MFU
STD_V2_20 = (2.253, 24.35)                       # 同作业 v2 截到 20 层
assert abs(STD_V2_20[1] / 100 * STD_V2_20[0] * 1155 - STD_EFF20_TF) < 0.2
STD_X = STD_START_S / STD_V2_20[0]
assert abs(STD_X - 5.73) < 0.005, STD_X
STD_END_S, STD_END_MFU, STD_END_TF = 3.923, 25.88, 1172.6   # v5，39 层，30 步格（第 13–20 步）
assert abs(STD_END_TF / STD_END_S / 1155 * 100 - STD_END_MFU) < 0.01
STD_IDEAL_S = STD_END_TF / 1155                  # 按峰值的理想一步 ≈ 1.015 s
STD_GAP_X = STD_END_S / STD_IDEAL_S              # ≈ 3.86 倍，就是 1 ÷ 25.88%
assert abs(STD_GAP_X - 100 / STD_END_MFU) < 0.002 and abs(STD_GAP_X - 3.86) < 0.005
STD_IDEAL_T, STD_GAP_T, STD_X_T = "%.2f" % STD_IDEAL_S, "%.2f" % STD_GAP_X, "%.2f" % STD_X
HERO_LONG_S, HERO_LONG_MFU = 3.941, 25.22       # v5 200 步长跑（第 5–199 步）
# 定稿后 300 步数值验证（三臂同作业，第 1–299 步逐步 loss 相对差的带符号均值）
V300_FINAL_VS_START, V300_FINAL_VS_REF, V300_STACK_VS_START = "−3.5e-5", "−3.3e-5", "−1.7e-6"
V300_LINE = "2e-5"                               # 站 25 验收用的线：|带符号均值| ≤ 2e-5
V300_GRAD_ONLY = "−3.0e-5"                       # 只开梯度整体 BF16 那一格（没有增长）
V300_BF16_COST = (4.202, 4.478)                  # 那三处 BF16 在定稿上值多少步时：带 / 不带（300 步作业第 5 步起中位数）
V300_BF16_COST_PCT = (V300_BF16_COST[1] / V300_BF16_COST[0] - 1) * 100   # 6.6%：三处改回 FP32，定稿要慢多少（分母是定稿，同项目报告口径）
assert abs(V300_BF16_COST_PCT - 6.6) < 0.05
# 站 27 的梯度组逐处单测（对站 25 那份配置，代价）：四处便宜的恢复，两处贵的保持
G6_CHEAP_MAX_PCT, G6_EXPERT_PCT, G6_ROUTER_PCT = 0.4, 4.0, 3.0
G6_ROUTER_WAIT_MS = 118                          # 路由那一处：计算 −5 ms，露出的专家权重收集等待 +118 ms
L26_CTL = (4.099, 4.104)                         # 站 26 同作业对照
L25_CTL = (4.102, 4.099)                         # 站 25 同作业对照：关掉那两处
N25_DRIFT = ("+6.8e-5", "−1.7e-5")             # 300 步带符号 loss 偏差：修正前 / 修正后（执行噪声量级）
for _st, _n, _s, _m, _p, _k in HALF[1:] + LONG[1:]:
    pass
assert abs((1 - 4.413 / 5.311) * 100 - 16.9) < 0.05 and abs((1 - 4.147 / F15_CTL) * 100 - 6.0) < 0.05
assert abs((1 - 4.678 / L18_CTL) * 100 - 2.3) < 0.05 and abs((1 - 4.337 / L19_CTL) * 100 - 7.3) < 0.05
assert abs((1 - 4.251 / L20_CTL) * 100 - 2.1) < 0.05 and abs((1 - S21_S / L21_CTL) * 100 - 0.8) < 0.05 and abs((1 - S22_S / L22_CTL) * 100 - 0.8) < 0.05 and abs((1 - S23_S / L23_CTL) * 100 - 0.3) < 0.05 and abs((1 - S24_S / L24_CTL) * 100 - 1.9) < 0.05
assert abs((1 - 4.804 / 5.553) * 100 - 13.5) < 0.05

# 开场「难在条件上」：常用手段为什么用不上（量过的代价）
HARD_TOK = (8192, 24576, 17.40, 25.91)            # 每芯 token 8192 → 24576：有效 MFU（倒序阶梯，上一步是去掉 splash 子块跳过那一格）
HARD_SEQ = (1.133, 2.198)                         # 序列 4096 → 32K ＋ 上下文并行 8，每芯 token 相同：步时（参照配方口径的阶梯）
HARD_MUON_PCT = 9.5                               # Muon 换回 AdamW：步时 −9.5%（倒序阶梯，对同作业重测的 2.040 s → 1.847 s）
assert abs((1 - 1.847 / 2.040) * 100 - HARD_MUON_PCT) < 0.05
HARD_FP8_X = 1.34                                 # 公开模型的参照阶梯上 FP8 → BF16：步时 ×1.34（本模型没量过）
HBM_GIB = 94.74                                  # 每设备 HBM 上限；收好的专家权重全部留到反向，全部 MoE 层加起来接近整块 HBM（推断）
assert round(HARD_TOK[3] - HARD_TOK[2], 1) == 8.5
SW1_0, SW1_1, SW1_2, SW1_3 = SW1
SW2_0, SW2_1, SW2_2, SW2_3 = SW2
SW2B_0, SW2B_1, SW2B_2, SW2B_3 = SW2B
FRONT_BASE_MFU_T, END_MFU_T, S21_MFU_T, S22_MFU_T, S23_MFU_T, S24_MFU_T = "2.30", "24.18", "23.56", "23.75", "23.83", "24.32"
S26_MFU_T = "24.23"
TARGET25_S = EFF_LONG / (0.25 * PEAK_DEV)      # 长文有效分子下有效 MFU 25% 要的步时（同项目报告：3.977 s）
assert abs(TARGET25_S - 3.977) < 0.001 and abs(EFF_LONG / END_S / PEAK_DEV * 100 - END_MFU) < 0.05
TARGET25_GAP_PCT = (1 - TARGET25_S / END_S) * 100           # 3.4%
TARGET25_GAP_RUN_PCT = (1 - TARGET25_S / RUN200_S) * 100    # 5.1%
assert abs(TARGET25_GAP_PCT - 3.4) < 0.05 and abs(TARGET25_GAP_RUN_PCT - 5.1) < 0.05, (TARGET25_GAP_PCT, TARGET25_GAP_RUN_PCT)


# ══ 开篇总览：阶梯曲线（fig8b-curve；只给开篇图用，各节正文另有自己的数）═══════════════════
# 横轴一站一格，纵轴步时（对数）。站 0–27 直接用上面 FRONT / HALF / LONG；定稿之后再两步（不编站号）。
# 出处：作者私有编年史总表、调优记录 §11.0000 / §15.5、项目报告总表；每格的原始作业名只在私有台账里。
CURVE_NAME = {   # 大跳的白话短名（≥5% 的跳里挑 8 个；相邻太挤的 3、4、15 不起名）
    1: "改成专家并行（8 组）", 2: "搬来已上线的注意力配置", 7: "优化器换切法只搬一段", 9: "token 排序挪回主核",
    12: "重分小核的活", 14: "梯度改 BF16", 17: "短文那套开关整包搬来", 19: "修白搬主权重",
}
CURVE_POST = [   # 定稿之后：(白话, 步时 s, 有效 MFU %, 对同作业对照 %, 同作业对照步时, 改了数值)
    ("路由先挑 top-k 再收集", 4.082, 24.39, -0.9, 4.120, False),   # 不逐位，但舍入点无增删
    ("融合核去掉耗时估计（绕开调度器挑锚点的问题）", 3.931, 25.33, -3.8, 4.088, True),
    ("调度门槛（照实填估计、门槛 3 ms；对照已含编译组合）", CE_TH_ONCARD, 25.74, -1.0, CE_TH_ONCARD_CTL, True),   # 对照＝同一台机器上的上一步 ＋ 编译组合；调度部分 30 步逐位，编译组合改了舍入点
]
assert "%.3f" % CURVE_POST[1][1] == CE_IHC0_T and CURVE_POST[1][4] == CE_CTL
for _n, _s, _m, _p, _c, _x in CURVE_POST:
    assert abs((_s / _c - 1) * 100 - _p) < 0.05, _n
    assert abs(EFF_LONG / _s / PEAK_DEV * 100 - _m) < 0.05, _n          # 长文有效分子 1148.2，站时与 MFU 对得上
CURVE_NUM = {14, 25, 26, 27}     # 站内刻意改了数值（精度开关）；定稿之后两步见 CURVE_POST 末列
CURVE_PREFETCH = (4.948, 5.388)  # 被否掉：20 层底座上预取下一层权重 ＋ 梯度规约后移一层，对照 → 加上（+8.9%）
CURVE_REJ = [    # (挨着哪一站（"p1" ＝ 定稿之后第 1 步）, 白话, 实测步时 s, 对它自己的对照 %)
    (3, "预取下一层权重", CURVE_PREFETCH[1], (CURVE_PREFETCH[1] / CURVE_PREFETCH[0] - 1) * 100),
    (20, "融合核照原样", IH_S, IH_PCT),
    ("p1", "核耗时按实测校准", CE["cal"][0], CE_PCT["cal"]),
]
assert abs(CURVE_REJ[0][3] - 8.9) < 0.05 and abs(CURVE_REJ[1][3] - 7.8) < 0.05 and abs(CURVE_REJ[2][3] - 9.4) < 0.05
CURVE_END_S, CURVE_END_MFU = CURVE_POST[-1][1], CURVE_POST[-1][2]        # 3.868 s / 25.74%（30 步口径）；定稿之后第二步 3.931 s 是第一次过有效 25%
CURVE_RUN200_S, CURVE_RUN200_MFU = 3.941, 25.22   # 最新配置的 200 步长跑（第 5–199 步均值，0 回放、0 丢 token）：长跑第一次过有效 25%
CURVE_RUN200_PREV = (4.018, 24.74)               # 上一版（定稿之后第二步）的 200 步长跑：没过 25%
assert abs(EFF_LONG / CURVE_RUN200_S / PEAK_DEV * 100 - CURVE_RUN200_MFU) < 0.05 and CURVE_RUN200_S < TARGET25_S
assert abs(EFF_LONG / CURVE_RUN200_PREV[0] / PEAK_DEV * 100 - CURVE_RUN200_PREV[1]) < 0.05 and CURVE_RUN200_PREV[0] > TARGET25_S
CURVE_RUN200_VS_PREV = (CURVE_RUN200_S / CURVE_RUN200_PREV[0] - 1) * 100     # −1.9%
assert abs(CURVE_RUN200_VS_PREV + 1.9) < 0.05, CURVE_RUN200_VS_PREV
CURVE_RUN200_GAP_PCT = (1 - TARGET25_S / CURVE_RUN200_S) * 100      # −0.9%：长跑已经比有效 25% 要的 3.977 秒快（负数＝已过）
CURVE_RUN200_GAP_MS = (CURVE_RUN200_S - TARGET25_S) * 1000          # 约 −35 ms
assert abs(CURVE_RUN200_GAP_PCT + 0.9) < 0.05 and -37 < CURVE_RUN200_GAP_MS < -34, (CURVE_RUN200_GAP_PCT, CURVE_RUN200_GAP_MS)
assert CURVE_END_S < TARGET25_S
CURVE_SEG_X = (FRONT_BASE_S / FRONT_END_S, HALF_START / HALF[-1][2], LONG_START / CURVE_END_S)   # 段内倍数 4.67 / 1.35 / 1.44
assert [round(x, 2) for x in CURVE_SEG_X] == [4.67, 1.35, 1.44], CURVE_SEG_X
CURVE_CHAIN_X = 1.0              # 选型记录：把每站「对上一站」串乘起来会得到约 9.1 倍，同一底座实测只有 5.80 倍 —— 所以开篇图不画串乘
for _st, _n, _s, _m, _p, _k in FRONT[1:] + HALF + LONG:
    CURVE_CHAIN_X *= 1 / (1 + _p / 100)
for _n, _s, _m, _p, _c, _x in CURVE_POST:
    CURVE_CHAIN_X *= 1 / (1 + _p / 100)
assert 9.0 < CURVE_CHAIN_X < 9.2 and CURVE_CHAIN_X > MILE20_X * 1.5, CURVE_CHAIN_X
CURVE_IDEAL_S = EFF_LONG / PEAK_DEV              # 长文上按峰值理想的一步：1148.2 ÷ 1155 ≈ 0.994 秒（本课推导）
CURVE_GAP_X = CURVE_END_S / CURVE_IDEAL_S        # 还差几倍：3.868 ÷ 0.994 ≈ 3.89（＝ 1 ÷ 有效 MFU，差在有效分子取整）
CURVE_GAP_RUN_X = CURVE_RUN200_S / CURVE_IDEAL_S # 按长跑口径：3.941 ÷ 0.994 ≈ 3.96（＝ 1 ÷ 25.22%）
assert abs(CURVE_GAP_X - 3.89) < 0.005 and abs(CURVE_GAP_RUN_X - 3.96) < 0.005 and abs(100 / CURVE_END_MFU - CURVE_GAP_X) < 0.01

# ── R4 补出处：正文里写成字面量、以前没登记的几处（来源都是作者私有调优文档）
DSV3_BUSY_AVG_BLOCKS = 50       # 4.2 / fig-ref：对方文本数据第 5–9 步最忙设备平均约 50 个子块（本讲模型几乎每步 66）
HW_MFU_FINAL = 36.5             # 11.3：定稿硬件 MFU（实际执行的矩阵运算，含重算、优化器、冗余；修正核的记账后）
FINAL_PROFILE_S = 4.122         # 11.3：定稿时间账那次多芯片 profile 的步时
FULL128_NORMAL_GIB, FULL128_HEADROOM_GIB = 88.99, 4.25   # 9.4：128 片全量正常步离线峰值与余量（作者调优记录）
RAW_HALF_MEM_GIB = 103.24                                # 第十二节 / fig-mile：原始代码放到半层底座要的显存（放不下）
HERO_START_MFU_T = "%.2f" % HERO_START_MFU
F0_BWD_GB = 19.3 + 38.7                          # 3.1：反向一层重收权重 ＋ FP32 规约梯度 ≈ 58 GB
F0_BWD_MS = F0_BWD_GB / 186 * 1000               # ≈ 312 ms（借第六节实测链路速度）
F0_BWD_X = F0_BWD_MS / 63                        # ≈ 5 倍（对反向一层专家矩阵乘 63 ms）
assert abs(F0_BWD_MS - 312) < 2 and abs(F0_BWD_X - 4.95) < 0.05
NOPREC_PRED_MULT = NOPREC_CTL * (LEGALIZER_S / 5.311) * (SML_S / 5.311) * (WO_SINGLE_S / 5.311)   # 6.3 出处：三个单项按相乘推
# 8.1 运行库回归与展开修法（作者调优记录：SparseCore 上做 ragged gather-reduce 的核，离线单核编译）
SCK_BUNDLES_OLD, SCK_BUNDLES_NEW = 39, 202       # 热循环每趟指令包：0.0.46 → 0.0.53.1（约 5.2 倍；0.0.51–0.0.53 区间 198–202）
SCK_PER_VMUL = (12.62, 2.47, 2.44)               # 每次向量乘摊到的指令包：新版原样 → 新版展开 8 次 → 旧版展开 8 次
SCK_PER_VMUL_OLD_RAW = 2.60                      # 旧版原样实测：39 个指令包 ÷ 15 次向量乘（作者调优记录 1B.3）；展开后的 2.47 回到旧水平
OPT_TAIL_SHOT_MS = (1094, 644)                   # 站 7 截图：反向结束到一步结束（作者 profile 截图口径）
# 站 12 的两个数（出处：作者私有的参照对比记录与调优日志第 25 批）
SC_BUSY_K1PK = (45, 44)                          # 站 12 前后两颗小核被占（并集）/ 步长 %：c15-ctl 84 / 88 → k1-pk 45 / 44
PIN_SC_PCT = 2.1                                  # 照参照把专家权重钉 SC1、token 钉 SC0：3.012 s，+2.1%（f1-pin）
CE_ANIM_BRACKET = (0.62, 11.91)                  # 9.5 动画第五幕：照实报 ＋ 默认门槛 / 门槛 3 ms 时 gate/up 收集括号里排进的计算（调度器估计，64 片拓扑扫描，×0.32；作者私有门槛扫描排名表）
CE_BRACKET_GATEUP = {"ctl": 10.4, "fk": 0.48, "fkm": 0.55, "fk0": 11.9}   # 9.5：gate/up 收集括号里排进的计算（ms，调度导出；作者调优记录 §15.3；0.66 / 0.77 是 down 那条）
WIN_SRC = "同项目另一个模型的调优日志第 2 批：ICI 流水开关离线让专家收集与矩阵乘重叠、上卡 +0.8%；规约改两颗小核离线窗口结构不变、上卡 −5.5%"
CE_LANE_QUEUE_MS = 17                            # 9.5：gate/up 收集在小核 1 上每层排队约 17 ms（作者调优记录 §16）
CE_T25 = (3.856, 4.011, 4.0, -5.1)                # 9.5：门槛 3 → 2.5 ms，同作业对 v5：上卡 3.856 → 4.011 s（+4.0%），判据预测 −5.1%（作者调优日志第 78 批）
# 第十一节「同一手段换场景方向会反」（作者调优日志第 77、78 批；同项目另一个更小的模型的回灌记录与台账 R07 / R09）
OTHER_PIN_PCT, OTHER_NOAGP_PCT = -3.3, -3.5          # 另一个模型（每设备 16K token）：钉核 −3.3%（开流水底座），去收集流水 −3.5%
OURS_PIN_PCT, OURS_NOAGP_PCT = (2.6, 8.3), 14        # 本讲模型：钉核三格 +2.6% 到 +8.3%；去收集流水约 +14%（第 5–9 步）
OTHER_MFU_SHORT_LONG = (10.77, 27.85)                # 另一个模型同一套配置：短文档 / 长图文的有效 MFU（%）
CE_STALL_MS = (1003, 176, 299, 150)                  # 9.5：每步停在完成点上的等待合计 / 前向 gate/up / 反向 gate/up / token 收集（ms）

# ── 第十一节：稀疏注意力核（DSA），照 MoE 的分工写（2026-11-24 补）────────────────────
# 出处：作者的稀疏核设计与逐轮记录（设计 05 / 06 / 08、案例 02、results/*.json；原始路径在私有台账）。
# 口径：一层注意力、单个设备、前向 ＋ 反向；32K、上下文并行 8（每设备 4096 个 query，key 收齐 32768），每个 query 挑 k ＝ 2048 个 key；
#       上下文并行下一步等最慢的那个设备，所以比「最慢的设备对最慢的设备」；稠密 ＝ 本讲模型调优用的块稀疏 splash 配置（按块掩码），同一进程。
#       两种宽度：32 头（同项目另一个更小的模型）／ 64 头（公开的 Hy4，本讲的模型）。挑选是真实的：公开的 Hy4 预览版权重在 CPU 上抓的一篇 32K 长文。
DSA_K, DSA_S32, DSA_T32 = 2048, 32768, 4096
# 训练里省的是 (query, key) 对的乘法，不是读 KV（本课推导）：
DSA_PAIRS_DENSE_32K = DSA_S32 * (DSA_S32 + 1) // 2          # ≈ 5.4 亿对（满因果）
DSA_PAIRS_SPARSE_32K = DSA_S32 * DSA_K                       # ≈ 6700 万对（上界，每个 query 挑满）
DSA_PAIRS_X_32K = DSA_PAIRS_DENSE_32K / DSA_PAIRS_SPARSE_32K
DSA_PAIRS_X_256K = (262144 * 262145 // 2) / (262144 * DSA_K)
assert round(DSA_PAIRS_X_32K) == 8 and round(DSA_PAIRS_X_256K) == 64
DSA_KV_READ_US = 32768 * 576 * 2 / 3.686e12 * 1e6            # 一层潜变量读一遍 ≈ 10 µs（每芯片 7.38 TB/s ÷ 2 个设备，均分是假设）
assert 9.5 < DSA_KV_READ_US < 10.8, DSA_KV_READ_US
DSA_BLOCK_ACTIVE_PCT = 100                                   # 块模拟：32K、k 2048／512／128、两种块、均匀与局部偏置 12 种组合，块激活率全部 100%
# 真实挑选的重叠：相邻 QB 个 query 的并集 ÷ k（ρ），32K 各层各数据的均值
DSA_RHO = {4: (1.31, 1.49), 8: (1.50, 1.87), 16: (1.71, 2.38)}
# 第 1 轮 → 第 6 轮（合成选法 local_half，32 头 QB 8 ρ 2.28 / 64 头 QB 4 ρ 1.45，只看前向，默认设置）
DSA_FWD_DENSE = (4.87, 9.72)
DSA_FWD_V1 = (43.4, 53.9)                                    # 主核每行一条 DMA（32 头那格只收集就 38.4 ms）
DSA_FWD_V2 = (12.5, 16.2)                                    # 潜变量整份放进片上暂存，主核按行向量取
DSA_V2_SLOW_X = DSA_FWD_V2[0] / DSA_FWD_DENSE[0]
assert abs(DSA_V2_SLOW_X - 2.57) < 0.02                      # 「还慢 2.6 倍」
DSA_FWD_V4_K1 = (14.0, 17.4)                                 # 小核收、主核算，一整段串着
DSA_FWD_V4_K16 = (8.8, 11.6)                                 # 切 16 段，小核收下一段时主核算这一段
DSA_V4_KSWEEP_32H = ((1, 13.9), (4, 10.9), (8, 9.5), (16, 8.8))
DSA_TC_ROW_NS = (13, 16)                                     # 主核每行一条 DMA：13–16 ns／行，1 KB 到 12 KB 行几乎不变（发射受限）
DSA_TC_SCALAR_PER_ROW = 11                                   # 主核向量按行取：每行约 11 条标量指令（离线编译产物计数）
DSA_SC_GATHER_MROWS = 420                                    # 小核间接收集：两颗每秒 4.2 亿行（1536 B 行，含写回）
DSA_SC_SCATTER_MROWS = 390                                   # 小核带加法的间接写：每秒 3.9 亿行（f32，确定性顺序）
DSA_FWD_GATHER_EXPOSED_MS = 0.85                             # 切段以后，前向等收集只露 0.85 ms（profile）
# 每收一行，后面跟多少乘加（本课推导）：DSA ＝ M × (576 ＋ 512)，M ＝ QB × 头数
DSA_MAC_PER_ROW = {512: 512 * 1088, 1024: 1024 * 1088}
assert DSA_MAC_PER_ROW[512] == 557056 and DSA_MAC_PER_ROW[1024] == 1114112
# 前向 ＋ 反向阶梯（每段内同口径；最慢的设备）。各元组：(32 头, 64 头)
DSA_LAD_SYN = {"dense": (15.0, 29.7), "v2": (60.6, 79.4), "v4": (27.1, 34.1), "v4g": (21.8, 30.6)}   # 合成选法，rank 0
DSA_LAD_REAL = {"dense": (15.7, 29.8), "r12": (18.6, 29.9), "qb": (15.3, 22.7), "r14": (14.6, 21.7), "dense14": (15.7, 30.0)}   # 真实挑选，默认设置
DSA_LAD_PROD = {"dense": (12.97, 25.68), "r20": (13.20, 21.86), "r21": (11.24, 18.29), "r24": (10.60, 17.09), "r28": (10.04, 16.02),
                "dense28": (12.98, 25.73)}                   # 真实挑选，生产配置的运行库设置，设备时间口径
DSA_RHO_QB = {"32h": ((8, 1.87, 2.08), (16, 2.37, 1.30), (32, 2.99, 0.82)), "64h": ((4, 1.50, 3.41), (8, 1.88, 2.10), (16, 2.38, 1.31))}   # (QB, ρ, 并集行数百万)
# 账本（元数据）：每组 4 层共用一份，前向反向共用（不含在上面的层耗时里）
DSA_META_STEPS = (("两次 scatter ＋ 逐段切片", 71), ("scatter 换成排序", 9.9), ("全局一张表、单键排序", 8.9),
                  ("排序写成 Pallas 双调网络", 5.6), ("压紧写成 Pallas 移位网络", 4.1), ("合并、标记、压紧一个核", 3.5))
DSA_META_FINAL = (3.1, 3.5)                                  # 定稿每组（32K，两种宽度、8 个设备的范围）
# 定稿（第 28 轮）：32K 最慢设备，及摊进每层的账本（每组 ÷ 4，推断）
DSA_FIN_32K = {"32h": (10.04, 12.98, 10.9), "64h": (16.02, 25.73, 16.9)}   # (稀疏, 稠密, 稀疏 ＋ 每层账本)
DSA_FIN_256K = {"32h": (31.3, 186.0, 33.2), "64h": (46.3, 377.6, 48.4)}     # 256K、上下文并行 32（每设备 8192 query），一本书一层的真实挑选
DSA_X_32K = tuple(round(DSA_FIN_32K[h][1] / DSA_FIN_32K[h][0], 2) for h in ("32h", "64h"))
DSA_X_32K_META = tuple(round(DSA_FIN_32K[h][1] / DSA_FIN_32K[h][2], 2) for h in ("32h", "64h"))
DSA_X_256K = tuple(round(DSA_FIN_256K[h][1] / DSA_FIN_256K[h][0], 1) for h in ("32h", "64h"))
assert DSA_X_32K == (1.29, 1.61) and DSA_X_32K_META == (1.19, 1.52) and DSA_X_256K == (5.9, 8.2), (DSA_X_32K, DSA_X_32K_META, DSA_X_256K)
DSA_FWD_SPLIT_PCT = 5.5                                      # 第 28 轮：前向核把行分两组交错，快约 5.5%，逐位不变
DSA_NUM_MAXREL = 3e-6                                        # 核内改精确算术：o / lse / dQ / dKV / d sink 对规格最大相对差 ≤ 3e-6
# 整层代理（一台主机 8 个设备、专家并行 8；注意力 ＋ MoE 一个程序前向 ＋ 反向；64 头；不是真实的层）
DSA_LAYER = {"moe": 30.2, "att_dense": 28.0, "att_sparse": 21.6, "layer_dense": 43.3, "layer_sparse": 52.0,
             "hidden_dense": 14.9, "wait_dense": 2.2, "wait_sparse": 14.3, "two_dense": 99.3, "two_sparse": 99.0}
assert abs(DSA_LAYER["moe"] + DSA_LAYER["att_dense"] - DSA_LAYER["layer_dense"] - DSA_LAYER["hidden_dense"]) < 0.11
assert round(DSA_LAYER["layer_sparse"] - DSA_LAYER["layer_dense"], 1) == 8.7

# ── 第十一节续：整模型（32 头的模型，64 片 v7x，每设备 16K token；2026-11-25 补）────────────────
# 32K：上下文并行 2 ＋ FSDP 64；256K：上下文并行 16 ＋ FSDP 8。两种长度每设备的 token、参数切分份数都一样。
# 选择：这个模型没有训过的 indexer，用按真实挑选统计拟合的合成选择（32K ρ(32) 2.85，256K 3.71），indexer 照常算。
DSA_WM_32K = {"dense": 4.503, "dsa": 5.167, "kd": 6.029, "kd_all": 8.132}       # 第 20–35 步均值
DSA_WM_256K = {"dense": 15.337, "dense_lock": 15.238, "dsa": 7.880, "kd": 8.843}  # 第 12–21 步中位数；dense 与 dsa 同一批
DSA_WM_X = (round(DSA_WM_256K["dense"] / DSA_WM_256K["dsa"], 2), round(DSA_WM_256K["dense"] / DSA_WM_256K["kd"], 2))
assert DSA_WM_X == (1.95, 1.73), DSA_WM_X
DSA_WM_X_LOCK = round(DSA_WM_256K["dense_lock"] / DSA_WM_256K["dsa"], 2)          # 换成锁定的稠密基线（推导，待同作业重测）
assert DSA_WM_X_LOCK == 1.93
DSA_WM_SLOW_32K_PCT = round((DSA_WM_32K["dsa"] / DSA_WM_32K["dense"] - 1) * 100)  # 32K 慢 15%
assert DSA_WM_SLOW_32K_PCT == 15
DSA_KD_COST = (round(DSA_WM_32K["kd"] - 5.180, 2), round(DSA_WM_256K["kd"] - DSA_WM_256K["dsa"], 2))   # 32K 对同代码不开 KD 的 5.180
assert DSA_KD_COST == (0.85, 0.96)
DSA_KD_S_EXTRA = round(DSA_WM_32K["kd_all"] - DSA_WM_32K["kd"], 1)              # S 层也各算一个 KL：多 2.1 s
assert DSA_KD_S_EXTRA == 2.1

# 分子（TFLOP／设备／步）。稠密有效分子 ＝ 线性层 ＋ MTP 头 ＋ 视觉 ＋ 注意力
DSA_LIN, DSA_MTP = 484.5, 35.0                                 # 投影、稠密／专家 FFN、输出头（含 MTP 层，×3）；MTP 输出头与输入投影
DSA_VIT = {"32k": 32.1, "256k": 4.1}
DSA_ATT_DENSE = {"32k": 923.6, "256k": 7388.7}               # 2·t·T·H·512／2 × 3 × 35 层
_t = 16384
assert abs(2 * _t * 262144 * 32 * 512 / 2 * 3 * 35 / 1e12 - DSA_ATT_DENSE["256k"]) < 0.1
assert abs(DSA_ATT_DENSE["256k"] / 8 - DSA_ATT_DENSE["32k"]) < 0.1
DSA_NUM_DENSE = {k: DSA_LIN + DSA_MTP + DSA_VIT[k] + DSA_ATT_DENSE[k] for k in ("32k", "256k")}
assert round(DSA_NUM_DENSE["32k"], 1) == 1475.2 and round(DSA_NUM_DENSE["256k"], 1) == 7912.3
DSA_ATT_SHARE = {k: DSA_ATT_DENSE[k] / DSA_NUM_DENSE[k] * 100 for k in DSA_NUM_DENSE}   # 63% → 93%
assert round(DSA_ATT_SHARE["32k"]) == 63 and round(DSA_ATT_SHARE["256k"]) == 93
DSA_SPLASH_EFF = {"32k": 51.6, "256k": 53.9}                  # 注意力核自己的效率：923.6／1.55 s、7388.7／11.86 s ÷ 1155
assert abs(DSA_ATT_DENSE["256k"] / 11.86 / PEAK_DEV * 100 - 53.9) < 0.1 and abs(DSA_ATT_DENSE["32k"] / 1.55 / PEAK_DEV * 100 - 51.6) < 0.1
# 注意力与其余矩阵乘（投影、FFN、输出头）一样多的长度（本课推导）：注意力 ∝ T
DSA_CROSS_T = 32768 * DSA_LIN / DSA_ATT_DENSE["32k"]
assert 17000 < DSA_CROSS_T < 17400, DSA_CROSS_T                  # ≈ 17K
def dsa_sparse_att(T, k=2048):                                   # 稀疏注意力的分子（照框架的 k 区域公式，非吸收式 256＋256 维，不计并集白算）
    return 2 * _t * T * 32 * 512 * (k / T - (k / T) ** 2 / 2) * 3 * 35 / 1e12
def dsa_indexer_score(T):                                        # indexer 打分：11 个 F 层、只前向
    return (2 * _t * T * 32 * 128 + 2 * _t * T * 32) / 2 * 11 / 1e12
assert round(dsa_sparse_att(32768), 1) == 111.8 and round(dsa_sparse_att(262144), 1) == 115.0
assert round(dsa_indexer_score(32768), 1) == 24.4 and round(dsa_indexer_score(262144), 1) == 195.0
# indexer 的三层折扣（本课推导）：每对 32×128 对主干 32×512 → 1/4；只前向 → 1/3；只在 35 层里的 11 层 → 11/35
DSA_IDX_DISCOUNT = (1 / 4) * (1 / 3) * (11 / 35)
assert abs(DSA_ATT_DENSE["256k"] * DSA_IDX_DISCOUNT - 193.5) < 0.2 and round(DSA_IDX_DISCOUNT * 100, 1) == 2.6
DSA_F_LAYERS, DSA_ALL_LAYERS = 11, 35                          # 层 0、8 组的首层、最后一层、MTP；其余 24 层借下标
DSA_S_MASS = (94, 99)                                          # S 层借 F 层的挑选，拿到自己最优 top-k 概率质量的 94–99%
# 三种分子下的 MFU（256K，不开 KD，7.880 s）
DSA_NUM_EXEC = {"32k": (690.3, 717.9), "256k": (836.1, 863.7)}    # 实际执行：不开 KD／F 层 KD
DSA_NUM_FRAME = {"32k": 919.4, "256k": 2523.4}                    # 框架自带计数（indexer 按 35 层 ×3）
DSA_FRAME_IDX_256K = 1861.6
assert round(dsa_indexer_score(262144) * 35 / 11 * 3, 1) == 1861.6
_mfu = lambda num, s: num / (s * PEAK_DEV) * 100
DSA_MFU3_256K = (_mfu(DSA_NUM_DENSE["256k"], 7.880), _mfu(DSA_NUM_FRAME["256k"], 7.880), _mfu(DSA_NUM_EXEC["256k"][0], 7.880))
assert [round(x, 1) for x in DSA_MFU3_256K] == [86.9, 27.7, 9.2], DSA_MFU3_256K
DSA_MFU_DENSE_256K = _mfu(DSA_NUM_DENSE["256k"], DSA_WM_256K["dense"])      # 44.67%
DSA_MFU_DENSE_LOCK = _mfu(DSA_NUM_DENSE["256k"], DSA_WM_256K["dense_lock"])  # 44.96%
assert round(DSA_MFU_DENSE_256K, 2) == 44.67 and round(DSA_MFU_DENSE_LOCK, 2) == 44.96
assert round(_mfu(DSA_NUM_EXEC["32k"][0], DSA_WM_32K["dsa"]), 2) == 11.57
# 一步拆账（毫秒，profile 中位步）：注意力核 | 注意力其余（投影等）| DSA 新增（indexer、账本、等小核）| MoE 与其余计算 | 露出的通信 | 视觉塔、优化器、空闲
DSA_STEP = {
    "32k_dense": (1550.0, 723.7, 0.0, 1169.6 + 344.0, 346.3, 357.2),
    "32k_dsa": (1092.7, 680.9, 264.3 + 91.8 + 129.2, 1318.1 + 443.4, 723.3, 367.5),
    "256k_dense": (11860.0, 1400.0, 0.0, 1211.7 + 339.1, 302.6, 158.9),
    "256k_dsa": (1476.2, 701.5, 1797.0 + 94.8 + 679.5, 1326.4 + 433.2, 1142.0, 164.9)}
for _k, _v in (("32k_dense", 4490.8), ("32k_dsa", 5111.2), ("256k_dense", 15272.3), ("256k_dsa", 7815.5)):
    assert abs(sum(DSA_STEP[_k]) - _v) < 0.2, (_k, sum(DSA_STEP[_k]))
DSA_IDX_MS = {"32k": 264.3, "256k": 1797.0}; DSA_SCWAIT_MS = {"32k": 129.2, "256k": 679.5}
# 阿姆达尔（本课推导）：只有注意力核那 11.86 s 会缩，缩到 312.4／7388.7；其余 3.41 s 不动
DSA_ATT_SIDE_TF = 115.0 + 195.0 + 2.4
DSA_ATT_SIDE_FRAC = DSA_ATT_SIDE_TF / DSA_ATT_DENSE["256k"]
assert round(DSA_ATT_SIDE_FRAC * 100, 1) == 4.2
DSA_AMDAHL_FLOOR = (15272.3 - 11860.0) / 1000 + 11.86 * DSA_ATT_SIDE_FRAC
DSA_AMDAHL_X = 15.2723 / DSA_AMDAHL_FLOOR
assert abs(DSA_AMDAHL_FLOOR - 3.91) < 0.02 and round(DSA_AMDAHL_X, 1) == 3.9, (DSA_AMDAHL_FLOOR, DSA_AMDAHL_X)
DSA_ATT_SIDE_NOW = 0.70 + 1.48 + 0.68 + 1.80 + 0.09            # 注意力这一侧现在 4.75 s
DSA_ATT_X_OURS = (round(13.26 / DSA_ATT_SIDE_NOW, 1), round(13.26 / 5.53, 1))
assert DSA_ATT_X_OURS == (2.8, 2.4)
DSA_GPU_X = (4.44, 4.07)                                       # GPU、128 头的形状，单层注意力模块（含投影）256K：不开 KD／开 KD
# 热身阶段（256K，只训 indexer）
DSA_WARM = (84.2, 70.49, 24.29, 14.3)                                # 旧版 → 主干稀疏且只对 indexer 求导 → 教师进 Pallas 核
DSA_WARM_TEACHER = (20.4, 24.2)                                # 四个稠密教师核 ／ profile 中位步
assert round(DSA_WARM_TEACHER[0] / DSA_WARM_TEACHER[1] * 100) == 84
DSA_WARM_HOURS = (round(1000 * DSA_WARM[0] / 3600, 1), round(1000 * DSA_WARM[2] / 3600, 1))
assert DSA_WARM_HOURS == (23.4, 6.7)
DSA_WARM_MEM_256K = (91.9, 23.6)                              # 256K：旧版 → 主干稀疏、只对 indexer 求导（估计总量 GiB）
# 稠密基线先锁定：同一份配置复测 15.299–15.337 s（±0.2% 内），锁定那一项快 94 ms、loss 逐位
DSA_DENSE_RETEST = (15.337, 15.299, 15.332)
assert max(DSA_DENSE_RETEST) / min(DSA_DENSE_RETEST) - 1 < 0.003
# 静态指令数预测在核代码变大时失效：预测 → 实测
DSA_STATIC_MISS = (("单段免比较 · 前向核", -13.9, 7.7), ("单段免比较 · 反向核", -9.1, 6.2), ("前向 kv 块 4096", 3.3, 21.0))
# 拼单的两笔账（32K、上下文并行 8、每设备每层前向；计算 ＝ 0.595 ms × ρ，64 头底数 1.19；收集 ＝ 行数 ÷ 4.2 亿行／秒）
DSA_QB_ACCT = ((8, 1.87, 197), (16, 2.38, 125), (32, 3.02, 79), (64, 3.82, 50))    # (单子大小 QB, ρ, 收集行数 万)
# S 层不重算学生（F 层算一次、传给组内各层；全层蒸馏，同作业）：32K 7.998 → 6.840 s，256K 11.252 → 9.944 s
DSA_KD_SHARED = {"32k": (7.998, 6.840), "256k": (11.252, 9.944)}
assert all(b < a for a, b in DSA_KD_SHARED.values())

# ── 11-25 夜间优化后的最终读数（同作业；256K 第 107 批，32K 第 106 批，64K／128K 第 108／109 批）──
DSA_FIN_LEN = {   # 长度: (稠密, 不开蒸馏, 全层蒸馏)，秒
    "32K": (4.589, 5.076, 6.082), "64K": (6.014, 5.338, 6.229), "128K": (8.991, 5.731, 6.654), "256K": (15.329, 6.510, 7.457)}
DSA_FIN_256K_FKD = 7.691                                     # 只蒸馏 F 层
DSA_FIN_X = {k: (round(v[0] / v[1], 2), round(v[0] / v[2], 2)) for k, v in DSA_FIN_LEN.items()}
assert DSA_FIN_X["256K"] == (2.35, 2.06) or DSA_FIN_X["256K"] == (2.36, 2.06), DSA_FIN_X
assert [DSA_FIN_X[k][0] for k in ("32K", "64K", "128K")] == [0.9, 1.13, 1.57]
DSA_FIN_SLOW_32K = round((DSA_FIN_LEN["32K"][1] / DSA_FIN_LEN["32K"][0] - 1) * 100)   # 32K 不开蒸馏慢 11%
assert DSA_FIN_SLOW_32K == 11
DSA_FIN_KD_EXTRA = [round(v[2] - v[1], 2) for v in DSA_FIN_LEN.values()]            # 开蒸馏比不开多 0.89–1.01 s
assert min(DSA_FIN_KD_EXTRA) >= 0.88 and max(DSA_FIN_KD_EXTRA) <= 1.01, DSA_FIN_KD_EXTRA
# 256K 不开蒸馏 6.510 s 的三种分子
DSA_MFU3_FIN = (_mfu(DSA_NUM_DENSE["256k"], 6.510), _mfu(DSA_NUM_FRAME["256k"], 6.510), _mfu(DSA_NUM_EXEC["256k"][0], 6.510))
assert [round(x, 1) for x in DSA_MFU3_FIN] == [105.2, 33.6, 11.1], DSA_MFU3_FIN
DSA_MFU_DENSE_SAMEJOB = _mfu(DSA_NUM_DENSE["256k"], 15.329)   # 44.69%
assert round(DSA_MFU_DENSE_SAMEJOB, 2) == 44.69
# 全层蒸馏一夜的阶段（256K，各阶段对同作业稠密）
DSA_KD_STAGES = (("修前：每个 S 层重算一遍学生", 11.252), ("S 层不重算学生", 9.944), ("再去三处重复：存残差、教师进核、反向核顺手出教师", 9.128),
                 ("加 indexer 有序 top-k 与流水、散射原地累加", 8.068), ("小核收集 4 路、F 层学生改写", 7.488), ("行长截断、indexer 每次 512 个 query", 7.457), ("教师只在反向", 7.092))
DSA_KD_EXTRA_BEFORE_AFTER = (2.1, 0.95)                        # 开蒸馏比不开多出的时间
DSA_IDX_256K = (1.80, 0.87)                                    # indexer 一夜：1.80 → 0.87 s；剩下打分核约 0.6 s 到向量单元下限
DSA_OPGROUP_256K = (1.77, 3.42)                                # 单层核心注意力算子组（含蒸馏，不含投影）256K：修前 → 最终

# ── 11-25 上午（教师只在反向、32K 学生两项、单层算子组、真实挑选、容量、确定性、热身）──
DSA_TBO_256K = (15.357, 7.465, 7.092)                         # 同作业：稠密、改前全层蒸馏、教师只在反向
DSA_TBO_X = (round(DSA_TBO_256K[0] / DSA_TBO_256K[1], 2), round(DSA_TBO_256K[0] / DSA_TBO_256K[2], 2))
assert DSA_TBO_X == (2.06, 2.17), DSA_TBO_X
DSA_TBO_32K = (4.606, 6.097, 5.845)                           # 32K 同作业：稠密、改前、教师只在反向（只 S 层）
DSA_32K_AM = (4.603, 6.097, 5.667)                            # 32K 再加 F 层教师进核 ＋ 学生反向从缓存起（学生散射不上小核）
DSA_KD_OVERHEAD = {"256K": (0.95, 0.58), "32K": (1.0, 0.58)}  # 开蒸馏比不开多出的时间
assert round(7.092 - 6.510, 2) == 0.58
DSA_TBO_COST = {"fwd_teacher_ms": 243, "bwd_extra_ms": 37}     # 前向教师核每步 243 ms；反向核顺手出教师多约 37 ms（拆账）
DSA_TBO_MFU = (96.6, 10.38)                                    # 256K 7.092 s：稠密等价、实际执行（分子 850.1）
assert round(_mfu(DSA_NUM_DENSE["256k"], 7.092) - 96.6, 1) == 0.0 or abs(_mfu(DSA_NUM_DENSE["256k"], 7.092) - 96.6) < 0.1
assert abs(_mfu(850.1, 7.092) - 10.38) < 0.01
# 单层核心注意力算子组（单层、CP＝1、不含投影，生产层均 (10F ＋ 24S)／34 含蒸馏），对开 sink 的稠密核
DSA_OPG_64K = {"splash_ms": 359.2, "before_ms": 278, "after_ms": 237}
assert round(359.2 / 278, 2) == 1.29 and round(359.2 / 237, 2) == 1.52
DSA_OPG_2X_GAP = round(237 - 359.2 / 2)                         # 到 2 倍还差每层约 57 ms
assert DSA_OPG_2X_GAP == 57
DSA_OPG_HIST = {"32K": (0.56, 0.84, 0.95), "64K": (0.89, 1.29, 1.52), "128K": (1.28, 2.27, None), "256K": (1.77, 3.42, None)}  # 修前、夜间组合、上午
# 64K 整模型天花板：稠密 6.014 s 里不随稀疏变的 2.90 s
DSA_64K_CEIL = round(6.014 / 2.90, 2)
assert 2.0 < DSA_64K_CEIL < 2.1, DSA_64K_CEIL
DSA_64K_EXTRA = (("稀疏核", 1.10), ("露出的通信", 0.68), ("蒸馏", 0.65), ("indexer、账本", 0.35), ("核外粘合", 0.35), ("等待", 0.12))
assert abs(sum(v for _, v in DSA_64K_EXTRA) - 3.27) < 0.03   # 分项四舍五入
# 真实挑选回放
DSA_REAL_32K = (5.967, 6.062, 2.52, 2.85)                      # 真实、合成步时；真实、合成 ρ(32)
DSA_REAL_256K_RHO = (3.86, 3.71)
DSA_CAP = {"256K": {"need_max": 726, "cap_old": (1.4, 720), "cap_new": (1.5, 768)}, "32K": {"need_max": 525, "cap": (1.2, 624)}}
assert 720 < 726 < 768 and 525 < 624
DSA_SCATTER_OFF_SLOW = (0.15, 2.2)                             # 关原地散射：以前慢约 0.15 s，现在 256K 慢约 2.2 s
DSA_WARM_NOW = 14.3                                            # 热身一步（前向统计跨重算保存、教师核 query 块 32）
DSA_WARM_NOW_HOURS = round(1000 * DSA_WARM_NOW / 3600)
assert DSA_WARM_NOW_HOURS == 4

# ── 11-25 下午：主报统一、64K 整模型、单层算子组改真实挑选、256K 真实挑选当前配置 ──
DSA_MAIN_256K = (15.335, 7.085)                                # 主报：同作业稠密、全层蒸馏（合成挑选，教师只在反向）
assert round(DSA_MAIN_256K[0] / DSA_MAIN_256K[1], 2) == 2.16
DSA_64K_WM = (6.017, 5.835)                                    # 64K 整模型同作业：稠密、全层蒸馏
assert round(DSA_64K_WM[0] / DSA_64K_WM[1], 2) == 1.03
DSA_REAL_256K_NOW = (15.316, 7.181, 7.085)                     # 当前配置：稠密、真实挑选、合成对照
assert round(DSA_REAL_256K_NOW[0] / DSA_REAL_256K_NOW[1], 2) == 2.13 and round((7.181 / 7.085 - 1) * 100, 1) == 1.4
DSA_REAL_256K_OLD = (7.460, 8.735)                             # 旧配置（前向里算教师）：合成、真实，慢 17%
assert round((8.735 / 7.460 - 1) * 100) == 17
DSA_OPG_REAL = {"32K": (95.0, 97.9, 83.6), "64K": (358.7, 215.2, 197.8), "128K": (1390.7, 516.3, 478.9)}   # 稠密核、推荐配置、本轮全部（真实挑选，ms）
assert [round(v[0] / v[2], 2) for v in DSA_OPG_REAL.values()] == [1.14, 1.81, 2.9]
assert [round(v[0] / v[1], 2) for v in DSA_OPG_REAL.values()] == [0.97, 1.67, 2.69]
DSA_OPG_REAL_NOQ = {"32K": 86.4, "64K": 203.6, "128K": 490.5}    # 主报：不含「q 行主序」（整模型慢 0.67 s，暂不推荐）
assert [round(DSA_OPG_REAL[k][0] / v, 2) for k, v in DSA_OPG_REAL_NOQ.items()] == [1.1, 1.76, 2.84]
DSA_QROW_256K = (7.181, 7.852)
DSA_OPG_64K_GAP_NOW = round(203.6 - 358.7 / 2)                 # 到 2 倍还差每层约 24 ms
assert DSA_OPG_64K_GAP_NOW == 24
DSA_TARGET_3X = round(15.335 / 3, 1)                           # 256K 整模型 3 倍要压到约 5.1 s
assert DSA_TARGET_3X == 5.1

# ── 11-25 晚：主报改真实挑选回放 ＋ 当前推荐配置；第二轮消融；到 3 倍的设计账 ──
DSA_REAL_LEN = {"32K": (4.601, 5.527), "64K": (6.015, 5.548), "128K": (8.986, 6.146), "256K": (15.316, 7.029)}   # 同作业：稠密、稀疏全层蒸馏（真实挑选）
DSA_REAL_LEN_X = {k: round(v[0] / v[1], 2) for k, v in DSA_REAL_LEN.items()}
assert DSA_REAL_LEN_X == {"32K": 0.83, "64K": 1.08, "128K": 1.46, "256K": 2.18}, DSA_REAL_LEN_X
DSA_N2_ADOPT = (("单层那三刀（反向去掉蒸馏门控、学生梯度转置、indexer 每块 1024 个 query）", -0.10), ("q 拆分（核直接收 q 的两块）", -0.05))
assert round(7.185 - 7.081, 2) == 0.10 and round(7.081 - 7.029, 2) == 0.05
DSA_N2_REJECT = (   # (候选, 256K 整模型多出的秒数, 时间去了哪)，真实挑选、同作业
    ("query 按行主序喂核", 0.67, "主核省 0.07；小核散射等待 ＋0.36、专家梯度规约等待 ＋0.21"),
    ("一单 16 个 query", 0.54, "核省 0.10；小核散射等待 ＋0.52"),
    ("专家梯度规约分块（最好的 4 块）", 0.03, "块间串行、每块在小核上单独排队，规约露出 460 → 602 毫秒"),
    ("学生梯度散射不走小核", 0.70, "没拆 profile，直接不用"),
    ("确定性向量散射（后备）", 1.71, "逐位有保证，但小核散射 0.86 → 2.29 秒"),
    ("在途 4 块 ＋ q 拆分", 0.77, "两刀都改小核上的调度，叠加反而慢"),
    ("q 拆分用在 128K", 0.87, "专家梯度规约等待 ＋1.15"),
)
assert round(7.852 - 7.181, 2) == 0.67 and round(7.717 - 7.179, 2) == 0.54 and round(7.217 - 7.187, 2) == 0.03
assert round(7.876 - 7.179, 2) == 0.70 and round(7.854 - 7.081, 2) == 0.77 and round(7.016 - 6.146, 2) == 0.87
DSA_DET_PAIRS = 55 + 3 * 3                                       # 现行 11 次运行两两 55 对 ＋ 三种换时序组合各 3 次
assert DSA_DET_PAIRS == 64
DSA_RHO_REORDER = (3.864, 3.818)                                 # 同一分片内重排 query：最好只降 1.2%
assert round((1 - 3.818 / 3.864) * 100, 1) == 1.2
# 3 倍的账（256K，秒）：稠密 profile 15.26 里 splash 11.84，其余 3.41 不随稀疏变
DSA_3X = {"dense": 15.32, "rest": 3.41, "dsa": 7.03}
DSA_3X_TARGET = round(DSA_3X["dense"] / 3, 2)
DSA_3X_ROOM = round(DSA_3X_TARGET - DSA_3X["rest"], 2)
DSA_3X_NOW = round(DSA_3X["dsa"] - DSA_3X["rest"], 2)
assert (DSA_3X_TARGET, DSA_3X_ROOM, DSA_3X_NOW) == (5.11, 1.70, 3.62)
DSA_3X_MINUS1 = round((DSA_3X["dense"] - 1) / (DSA_3X["dsa"] - 1), 2)   # 非注意力两边同减 1 秒
assert DSA_3X_MINUS1 == 2.37
# 前向（256K，拆账那一步：DSA 7.117 s profile，同作业稠密 15.266 s），毫秒
DSA_FWD = {"dsa": {"pallas": 1171.5, "xla": 764.9, "coll": 580.5, "sc": 115.6}, "dense": {"pallas": 4952.9, "xla": 614.6, "coll": 142.4, "sc": 4.8}}
DSA_FWD_TOT = (2635.4, 5716.5)
assert abs(sum(DSA_FWD["dsa"].values()) - 2632.5) < 0.1 and round(DSA_FWD_TOT[1] / DSA_FWD_TOT[0], 2) == 2.17
DSA_FWD_3X = round(DSA_FWD_TOT[1] / 3, 1)
assert DSA_FWD_3X == 1905.5
DSA_FWD_AG = (483, 14.7)                                         # FSDP 权重 all-gather 露出：DSA、稠密（同样收 121.7 GB）
# indexer：收 KV 而不是传 Q（每设备 16384 个 token）
DSA_IDX_K_MIB = 16384 * 128 * 2 / 2 ** 20                         # 4 MiB
DSA_IDX_Q_MIB = 16384 * 32 * 128 * 2 / 2 ** 20                    # 128 MiB
assert DSA_IDX_K_MIB == 4 and DSA_IDX_Q_MIB == 128 and round(DSA_IDX_Q_MIB * 15 / 1024, 1) == 1.9

# ── 第十二节（11-28 补）：四个长度一套配置；排先后、按下标求导、写栅栏；扁平层结构；调度的边界；3 倍的预算 ──
# 四个长度统一一套配置（含路由按整数下标求导），同作业、第 12–21 步中位：稠密、稀疏
DSA_UNI_LEN = {"32K": (4.608, 4.861), "64K": (6.018, 5.055), "128K": (8.988, 5.553), "256K": (15.306, 6.506)}
DSA_UNI_X = {k: round(v[0] / v[1], 2) for k, v in DSA_UNI_LEN.items()}
assert DSA_UNI_X == {"32K": 0.95, "64K": 1.19, "128K": 1.62, "256K": 2.35}, DSA_UNI_X
# 同一套、但路由仍按浮点相等求导（另一批同作业）
DSA_UNI_NOR = {"32K": (4.600, 4.752), "64K": (6.019, 4.936), "128K": (8.976, 5.432), "256K": (15.310, 6.381)}
DSA_UNI_NOR_X = {k: round(v[0] / v[1], 2) for k, v in DSA_UNI_NOR.items()}
assert DSA_UNI_NOR_X == {"32K": 0.97, "64K": 1.22, "128K": 1.65, "256K": 2.40}, DSA_UNI_NOR_X
DSA_ROUTER_COST_MS = {"32K": 105, "64K": 124, "128K": 121, "256K": 123}   # 按整数下标求导，同产物对比的代价
# 加写栅栏、前后向暂存两块轮转以后再同作业复测：稠密、稀疏
DSA_UNI_LATEST = {"32K": (4.601, 4.858), "64K": (6.025, 5.052), "128K": (8.973, 5.561), "256K": (15.298, 6.508)}
assert all(abs(DSA_UNI_LATEST[k][0] / DSA_UNI_LATEST[k][1] - DSA_UNI_X[k]) < 0.01 for k in DSA_UNI_X)
# 256K 从 2.18 到 2.35 的路（每一格各自同作业对稠密；秒）
DSA_UNI_PATH = (("第二轮之后（11.8）", 7.029, 15.316),
                ("专家权重收集提前发 ＋ 统计量攒批", 6.812, 15.333),
                ("专家梯度跨卡规约改 BF16（改数值，过了准入）", 6.498, 15.305),
                ("两项通信重叠", 6.398, 15.314),
                ("四个长度统一一套", 6.381, 15.310),
                ("路由改按整数下标求导", 6.506, 15.306))
assert [round(d / s, 2) for _l, s, d in DSA_UNI_PATH] == [2.18, 2.25, 2.36, 2.39, 2.40, 2.35]
# 排先后：反向逐块重收集，在途上限 4 块
DSA_BARRIER_N = (349, 404)        # 编译前的 optimization_barrier 个数；最终 HLO 里 0 个
DSA_BARRIER_LIVE = (4, 8)         # 暂存同时存活份数：应为 4，屏障失效的循环体里 8
DSA_BARRIER_PEAK_UP = (1.3, 5.2)  # 编译峰值多出的 GiB
DSA_BARRIER_OOM = (89.59, 99.33)  # 一个 32K 程序：屏障版编译峰值（上限 94.74，编不过）
DSA_TIE_N = 115                   # 同一程序里空调用一个不少
DSA_TIE_COPY_MB = 2.5             # 原位别名带来的下标小拷贝，每份；约 25 份
DSA_SLOTS_TIES = (85, 55, 25)     # 256K 程序里的空调用：只用空内核 → 反向轮转 → 前向也轮转
assert DSA_BARRIER_OOM[1] > 94.74 > DSA_BARRIER_OOM[0]
# 写栅栏
DSA_FENCE_STALE = (75, 3732)      # 单卡微基准：不加栅栏 75 次，3732 个元素读到旧值；加了 0 个
DSA_FENCE_POS = (10, 10, 8, 8)    # 正对照：不加栅栏 10/10 份第 0 步就分叉；加了 8/8 份 24 步逐位
DSA_FENCE_COST_MS = (3, 6)        # 整模型每步，约 0.1%
DSA_FENCE_LONG = (7148, 8670)     # 长跑：栅栏版 7148 运行步、向量后备 8670 运行步，0 次分叉
assert DSA_FENCE_COST_MS[1] / 6400.0 < 0.001
# 浮点相等定位：CPU 上的最小演示（4096 token × 256 专家 × k ＝ 8，挑 5% 槽位把「重算的那份」挪 1 ulp）
DSA_FEQ_DEMO = (4096, 256, 8, 1517)
assert abs(DSA_FEQ_DEMO[3] / (DSA_FEQ_DEMO[0] * DSA_FEQ_DEMO[2]) - 0.046) < 0.001
# 扁平层结构（256K，同作业；秒）
DSA_FLAT_RAW = (6.612, 7.442)          # 两边都不带手工调优：嵌套、扁平
DSA_FLAT_TUNED = (6.514, 7.263)        # 两边全套调优
DSA_FLAT_CHAIN = 6.733                 # 扁平 ＋ 层序约束（激活和权重都约束）
DSA_FLAT_BEST = (6.502, 6.669)         # 扁平 ＋ 只约束激活（同一产物复跑 6.671）
DSA_FLAT_PEAK = (79.7, 87.5)           # 离线峰值 GiB：嵌套、扁平
DSA_FLAT_SHORT = {"32K": (4.858, 5.045), "64K": (5.064, 5.232), "128K": (5.559, 5.780)}
assert round(DSA_FLAT_RAW[1] - DSA_FLAT_RAW[0], 2) == 0.83 and round(DSA_FLAT_TUNED[1] - DSA_FLAT_CHAIN, 2) == 0.53
assert round(DSA_FLAT_BEST[1] - DSA_FLAT_BEST[0], 2) == 0.17
assert [round(b - a, 2) for a, b in DSA_FLAT_SHORT.values()] == [0.19, 0.17, 0.22]
# 调度的边界：露出最多的几条通信，「现在的窗口」与「最早合法发起 → 用」之间各有多少主核计算（ms，profile 实测时长求和）
DSA_POT = (   # (通信, 每条等待, 小核执行, 现在窗口里的计算, 最早发起到用之间的计算, 这一段里小核上排着谁)
    ("S 层专家梯度规约", 5.26, 6.6, 2.7, 50.7, "数据格式 34、行收集 23、散射 20"),
    ("F 层注意力投影权重重收", 8.06, None, 9.3, 86.1, "行收集 72、散射 46、权重收集 24"),
    ("F 层专家梯度规约", 3.14, 4.4, 10.6, 87.4, "行收集 72、散射 46"),
    ("F 层专家权重收集", 3.25, 4.5, 3.9, 31.5, "数据格式 31、行收集 24"),
    ("S 层专家权重收集", 1.89, 3.9, 3.8, 15.2, "行收集 24、数据格式 9"),
    ("S 层专家权重重收（反向）", 4.02, 2.0, 0.1, 3.4, "迭代里前面只有 3.4 毫秒"),
)
DSA_SC_FULL = (99, 92)            # S 层专家梯度规约那一段两颗小核的忙碌率（%）
DSA_REORDER_CEIL = (4, 1, 2)      # 能做的合计上限约 4%，现实 1–2%
# 3 倍的预算（256K，profile 中位步，ms）
DSA_BUD_TC = (("稀疏注意力的主核核", 1796), ("逐元素", 1126), ("换布局与拷贝", 659), ("稠密矩阵乘", 657),
              ("MoE 分组矩阵乘", 449), ("主核上的集合通信", 203), ("蒸馏", 152))
DSA_BUD = {"tc": 5044, "sc0": 3811, "sc1": 3200, "wait": 1355, "now": 6451, "seg": 5228, "target": 5100}
assert abs(sum(v for _k, v in DSA_BUD_TC) - DSA_BUD["tc"]) <= 3
assert max(DSA_BUD["tc"], DSA_BUD["sc0"], DSA_BUD["sc1"]) == 5044 and DSA_BUD["target"] - 5044 == 56
assert round(15.31 / 3, 2) == 5.10 and round(15.31 / 5.044, 2) == 3.04
assert abs(DSA_BUD["tc"] + DSA_BUD["wait"] + 50 - DSA_BUD["now"]) <= 5
# ── 12.8（11-28 补）：dKV 散射在途加载 2 → 4 槽 ──
DSA_SCAT_SC = ((861, 778), (461, 422))     # 每步 dKV 散射的小核时间（两核，ms）：2 槽 → 4 槽
DSA_SCAT_BW = {"seq": 3.17, "sadd": 2.33, "prod": 1.24, "now": 1.32}   # 两核 TB/s：顺序搬运峰值、间接 scatter-add 峰值、生产核同配置（16 行／2 槽）、现状按字节
DSA_SCAT_UTIL = round(DSA_SCAT_BW["now"] / DSA_SCAT_BW["sadd"] * 100)
assert DSA_SCAT_UTIL == 57
DSA_SCAT_REPRO = (2.55, 2.56)              # 回放形状合成输入跑生产核 vs profile 实测（ms／次）
DSA_SCAT_FIT = (("描述符加载延迟", 42), ("部分行字节", 39), ("累加缓冲读写", 10), ("子 tile 遍历", 10))
DSA_SCAT_UNIT = {2: 2.52, 3: 1.43, 4: 1.34}  # 640 宽每次调用 ms
assert round((1 - DSA_SCAT_UNIT[4] / DSA_SCAT_UNIT[2]) * 100) == 47
DSA_SCAT_STEP = (6.518, 6.326, 6.318)      # 256K 同作业：2 槽、3 槽、4 槽（秒）
assert round(DSA_SCAT_STEP[0] - DSA_SCAT_STEP[2], 3) == 0.200 and round((1 - 6.318 / 6.518) * 100, 1) == 3.1
DSA_SCAT_DENSE = 15.325                    # 这一作业没带稠密格；同一常驻上最近一格稠密
assert round(DSA_SCAT_DENSE / 6.518, 2) == 2.35 and round(DSA_SCAT_DENSE / 6.318, 2) == 2.43 and round(15.306 / 6.318, 2) == 2.42
DSA_SCAT_WAIT = (1348, 1126)               # 主核等异步完成的合计（ms／步）
DSA_SCAT_SAVED_SC = sum(DSA_SCAT_SC[0]) - sum(DSA_SCAT_SC[1])
assert DSA_SCAT_SAVED_SC == 756
DSA_SCAT_PATH = (("小核时间省（两核合计）", 756), ("单核墙钟（两核并行）", 370), ("其中原在关键路径上", 220), ("主核抢 HBM 变慢（推断）", -20), ("一步实际省", 200))
assert DSA_SCAT_WAIT[0] - DSA_SCAT_WAIT[1] == 222
# ── 12.9（11-28 补）：top-k 第一级车道错开 ──
DSA_TOPK_T = {"1/4": (2.905, 1.106), "1/2": (2.905, 1.690), "3/4": (2.905, 2.306), "1": (2.909, 2.900)}   # 第一级每次调用 ms：原映射 → 每波错开一位（单测）
DSA_TOPK_FIT = (0.51, 2.39)                # 错开后 t ≈ 0.51 + 2.39 f（ms，单测；R16 改：原写 0.52 是把生产的截距 0.52 ＋ 1.31 f 混进来了，出处案例 07 §6 写 0.51）
assert all(abs(DSA_TOPK_FIT[0] + DSA_TOPK_FIT[1] * f - DSA_TOPK_T[k][1]) < 0.06 for k, f in (("1/4", .25), ("1/2", .5), ("3/4", .75), ("1", 1.0)))
DSA_TOPK_PROD = (1.83, 176, 323, 21)       # 生产第一级每次 ms、每步次数、每颗 SC 每步 ms、有效带宽占顺序峰值 %
assert abs(1.833 * 176 - 322.6) < 0.1
DSA_TOPK_STEP = (6.316, 6.209)             # 256K 严格同作业：4 槽、4 槽 ＋ 错开（秒）
DSA_TOPK_X = (2.423, 2.465)
assert abs(15.305 / 6.316 - 2.423) < 0.001 and abs(15.305 / 6.209 - 2.465) < 0.001
assert round((DSA_TOPK_STEP[0] - DSA_TOPK_STEP[1]) * 1000) == 107 and round((6.518 - 6.209) * 1000) == 309 and round((1 - 6.209 / 6.518) * 100, 1) == 4.7
DSA_TOPK_EST = 115                         # 推算每颗 SC 每步省（0.65 ms × 176）
assert round((1.833 - (0.52 + 1.31 * 0.5)) * 176) == 116

# ── 第二节尺子：生效开关乙是尺子的几倍（E1 11-29 夜追加）──
SML_X = (5.311 - SML_S) / RULER_SAME
assert abs(SML_X - 109) < 0.1, SML_X
