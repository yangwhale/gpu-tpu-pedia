# -*- coding: utf-8 -*-
"""专题九 第十四节「换一个模型：一夜七刀」（公开的 Hy4 flash）用到的数（2026-12-06 补）。

公开仓库只写口径；每个数的原始出处（哪份记录、哪个作业、哪一节案例）记在作者的私有出处台账。
口径：64 片 v7x（128 个设备）、32K 图文第二阶段、每设备每微批 8192 token、真实长图文数据；
性能格一律从随机权重起跑（路由负载最不均，只看相对），每步一个微批（GA 1）；
12-05 起统一成 19 步取第 6–15 步中位，同一批放基线复本当噪声尺子。
有效 MFU ＝ 746.46 TFLOP（每设备每微批，按公开发布版的张量形状逐层数矩阵乘：训练按前向 × 3，
扣跨文档注意力和填充，没有 MTP 不补，视觉塔按实际图像块数）÷ 步时 ÷ 1155 TFLOP/s。
"""

PEAK = 1155.0                 # TFLOP/s，v7x 每设备 BF16
EFF_TF = 746.46               # 每设备每微批的有效分子（不含视觉塔 730.66 ＋ 视觉塔约 15.8）
assert abs(730.66 + 15.8 - EFF_TF) < 0.01


def mfu(t):
    return EFF_TF / t / PEAK * 100


# ── 全程：(站, 改了什么, 每微批步时秒, 口径) ──
# 第 0 站是第一次上卡（一步 8 个微批，折成每微批）；0′ 起每步一个微批
START_GA8 = 9.31              # 74.50 秒 ÷ 8，有效 6.94%
START = 9.668                 # 同样的起点，每步一个微批，有效 6.69%
QKCLIP = 6.190                # 最大 logit 由注意力核顺手给出：−36.0%
BUF4 = 7.019                  # 缓冲 4 倍 ＋ 整步回放：＋13%（为了一个 token 都不丢）
PORT = 5.234                  # 重排切法（CP4·DP32 × EP8·FS16）＋照搬主线 Hy4 的专家路径（环形派发）：对同作业 a2a 版 6.947 −24.7%
PORT_A2A = 6.947
B5 = 4.760                    # 七刀之前的基线（新配方、19 步窗口；三处小修合成）
B7 = 4.244                    # ＋ 搬运核改发搬运的方式（对同作业 4.756）
B7_BASE = 4.756
B8 = 4.020                    # ＋ 优化器批轴专家在前
B10 = 3.705                   # ＋ 只开 3D 分组矩阵乘 ＋ 存下 token 合并规约的输出
B11 = 3.548                   # ＋ 滑窗带状核 ＋ 边界只发 KV 潜变量（对同批 复本 3.702）
B11_BASE = 3.702
B13 = 3.479                   # ＋ 小参数梯度固定求和次序（步时不变）＋ 路由排序换打包键
B14 = 3.243                   # ＋ 激活只算有效行（两个复本均值，19 步互相逐位）
assert abs(START_GA8 - 74.50 / 8) < 0.005
assert abs(mfu(START_GA8) - 6.94) < 0.01 and abs(mfu(START) - 6.68) < 0.02
assert abs(mfu(QKCLIP) - 10.44) < 0.01 and abs((START - QKCLIP) / START * 100 - 36.0) < 0.05
assert abs((BUF4 - QKCLIP) / QKCLIP * 100 - 13.4) < 0.1
assert abs((PORT_A2A - PORT) / PORT_A2A * 100 - 24.7) < 0.05 and abs(mfu(PORT) - 12.35) < 0.01
assert abs(mfu(B5) - 13.58) < 0.01 and abs(mfu(B7) - 15.23) < 0.01 and abs(mfu(B8) - 16.08) < 0.01
assert abs(mfu(B10) - 17.44) < 0.01 and abs(mfu(B11) - 18.22) < 0.01 and abs(mfu(B13) - 18.58) < 0.01
assert abs(mfu(B14) - 19.93) < 0.01
assert abs((B7_BASE - B7) / B7_BASE * 100 - 10.8) < 0.05
assert abs((B11_BASE - B11) / B11_BASE * 100 - 4.2) < 0.05
assert abs((B13 - B14) / B13 * 100 - 6.8) < 0.05
# 一夜七刀：从七刀之前到七刀之后
NIGHT_X = round(B5 / B14, 3)
assert abs((B5 - B14) / B5 * 100 - 31.9) < 0.1, (B5 - B14) / B5
TOTAL_X = round(START_GA8 / B14, 2)          # 起点到终点（口径不同，只作直观参考）
assert TOTAL_X == 2.87, TOTAL_X

# 七刀各自同作业（或同批）对照：(白话名, 前, 后)
CUTS = (
    ("搬运核改发搬运的方式", 4.756, 4.244),
    ("优化器批轴专家在前", 4.244, 4.020),
    ("只开 3D 分组矩阵乘", 4.027, 3.796),
    ("存下 token 合并规约的输出", 4.030, 3.905),
    ("滑窗带状核 ＋ 边界只发 KV 潜变量", 3.702, 3.548),
    ("路由排序换打包键", 3.700, 3.634),
    ("激活只算有效行", 3.479, 3.243),
)
CUTS_PCT = tuple(round((a - b) / a * 100, 1) for _n, a, b in CUTS)
assert CUTS_PCT == (10.8, 5.3, 5.7, 3.1, 4.2, 1.8, 6.8), CUTS_PCT

# ── 对主线 Hy4 推荐配置的「每 TFLOP」：同集群复跑 3.8115 秒 / 26.64% ──
MAIN_STEP, MAIN_TF = 3.8115, 1172.6
assert abs(MAIN_TF / MAIN_STEP / PEAK * 100 - 26.64) < 0.01
# 每 TFLOP 倍数 ＝ 两边有效 MFU 之比（26.64 ÷ 13.58、26.64 ÷ 19.93）；token 数、层数、结构差都在里面，只当量级


def per_tf_x(t):
    return (t / EFF_TF) / (MAIN_STEP / MAIN_TF)


PERTF_B5 = round(per_tf_x(B5), 2)
PERTF_B14 = round(per_tf_x(B14), 2)
assert (PERTF_B5, PERTF_B14) == (1.96, 1.34), (PERTF_B5, PERTF_B14)
LINE25 = round(EFF_TF / 0.25 / PEAK, 3)      # 25% 线
assert LINE25 == 2.585
GAP25 = round((B14 - LINE25) / B14 * 100)
assert GAP25 == 20

# ── 起点拆账（第一次上卡那一份 profile，9.50 秒一个微批）──
QKCLIP_OUT_S, QKCLIP_OUT_PCT = 3.62, 38      # 核外把整段 q·k 再算一遍：3.62 秒，占 38%
assert abs(QKCLIP_OUT_S / 9.50 * 100 - 38) < 0.5

# ── 对账：两边解析后的完整配置逐键比 ──
KEYS_ALL, KEYS_SAME = 1430, 1195
NOEFFECT = 3                                  # 值一样、没生效的三处（都用最终程序证实）
PERMUTE_BEFORE, PERMUTE_AFTER = 40, 4         # 优化器专家重排：多出的点对点搬运条数，改批轴前后
OPT_WAIT = (0.28, 0.18, 0.27, 0.05)           # 优化器段：flash 0.28 秒里等 0.18；主线 0.27 秒里等 0.05
LANE_COPY = (4.758, 4.860)                    # 照搬「专家权重收集钉小核 1」：+2.1%，逐位
assert abs((LANE_COPY[1] - LANE_COPY[0]) / LANE_COPY[0] * 100 - 2.1) < 0.05
LANE_COPY2 = 4.865                            # 再把梯度规约挪到小核 0：+2.2%（2.25%，同一个基线 4.758）
assert abs((LANE_COPY2 - LANE_COPY[0]) / LANE_COPY[0] * 100 - 2.2) < 0.06
LANE_COPY_SUM_MS = (42, 129, 7, 22, 102)      # 反向重收露出 42→129、前向 7→22，合计 +102 毫秒 ＝ 步时 +102
assert (LANE_COPY_SUM_MS[1] - LANE_COPY_SUM_MS[0]) + (LANE_COPY_SUM_MS[3] - LANE_COPY_SUM_MS[2]) == LANE_COPY_SUM_MS[4]

# ── 第一刀：两颗搬运核（一行一条搬运）──
DMA_TOK, DMA_TOPK, DMA_EP = 65536, 16, 8      # 每个专家组 65,536 个 token、每个挑 16 位专家、8 个分片
DMA_ROWS = DMA_TOK * DMA_TOPK // DMA_EP       # 一次调用一个分片约 131,072 行 ＝ 128K 行，一行一条搬运
assert DMA_ROWS == 131072
DMA_NS_ROW = 9.8                              # 实测每行约 9.8 纳秒（发一条搬运的指令开销）
assert abs(DMA_ROWS * DMA_NS_ROW * 1e-6 - 1.28) < 0.01   # ≈ 1.3 毫秒，对上 gather 每次 1.37 毫秒
DMA_CALLS = 123                               # 每步各 123 次
DMA_PER_STEP_M = round(DMA_ROWS * DMA_CALLS * 2 / 1e6)   # 每步约 3200 万条（本课推导，两个核合计）
assert DMA_PER_STEP_M == 32
DMA_CALL_MS = ((1.375, 0.598), (2.188, 0.693))  # gather、gather-reduce 每次：改前 → 改后（profile）
DMA_GAIN = (0.54, 0.28, 0.26)                 # profile 两格差 0.54 秒 ＝ 核自己 0.28 ＋ 小核集合通信变快 0.26
assert abs(DMA_GAIN[1] + DMA_GAIN[2] - DMA_GAIN[0]) < 1e-9
assert abs(sum((a - b) * DMA_CALLS for a, b in DMA_CALL_MS) / 1000 - 0.28) < 0.01
DMA_BUNDLE = (16.4, 13, 4.1)                  # 每行 16.4 个指令包里约 13 个是越界检查；去掉只剩 4.1

# ── 3D 布局编不过：每个 token 12 行 ──
D0 = 1536 // 128                              # 专家潜变量 1536 维按 (12, 128) 存一行
assert D0 == 12 and D0 % 8 != 0 and 24 % 8 == 0
D0_U32 = D0 // 2                              # 按 32 位看是每 token 6 行（报错里的形状）
V1_COPY_MS = (371, 460)                       # 暂存拷贝版：分组矩阵乘核 371 → 460 毫秒，多出约 90
V2_RESULT = (4.027, 3.796)                    # 零拷贝版只开 3D 分组矩阵乘：−5.7%，和底座逐位
BUNDLES_2D_V1_V2 = (5313, 7494, 6194)

# ── 行数 × 行宽 ──
ROWS_X = 2 * 2                                # 每设备 token 2 倍 × 每个 token 挑的专家 2 倍
WIDTH_X = 6144 // 1536                        # 主线隐藏维 6144，flash 路由专家在 1536 维专家潜变量里算
assert ROWS_X == WIDTH_X == 4                 # 派发的字节两边相等
ACT_X = ROWS_X * (2 * 1536) / (2 * 2048)      # 激活缓冲：行数 × (门 ＋ 上投影宽)，主线专家中间维 2048
assert ACT_X == 3.0
ACT_TIME_X = 3.2                              # 实测耗时 3.2 倍
SORT_SLOTS = DMA_TOK * DMA_TOPK               # 每层 1,048,576 个路由槽位
assert SORT_SLOTS == 1048576
SORT_MS = (156.4, 69.4)                       # 排序那一项每步 156 → 69 毫秒（打包键）
SORT_STEP_MS = 67                             # 步时只少 67 毫秒
SORT_X = round(155.7 / 34.4, 1)               # 槽位多 4 倍，整项排序时间涨 4.5 倍（主线同一项每步 34.4 毫秒）
assert SORT_X == 4.5

# ── 滑窗：边界只发 KV 潜变量 ──
HALO_VALS = (64 * 512, 512 + 64)              # 展开后的 K/V 每 token 64 × 512 个值 → 潜变量 ＋ 位置部分 576 个
assert round(HALO_VALS[0] / HALO_VALS[1]) == 57
HALO_WAIT_MS = (44.7, 70, 61)                 # 边界交换的耗时（从完成端挪到发起端）：同代码基线 44.7 → 两次实测 70.2／61.1 毫秒（没降）
SWA_KERNEL_MS = (2.88, 0.87)                  # 单层前向核：2.88 → 0.87 毫秒
SWA_STEPS = (1536, 128)                       # 每层网格步数
SWA_SAVED = (204, 168)                        # 省下的注意力计算 204 毫秒，profile 中位步只少 168（日志 −164；七刀表同批 3.702 → 3.548 是 −154）
assert round((B11_BASE - B11) * 1000) == 154 and SWA_SAVED[1] != 164

# ── 被等待吃回去的几处：(白话名, 省下的计算毫秒, 步时实际少毫秒) ──
EATEN = (("滑窗带状核 ＋ 边界只发 KV 潜变量", 204, 168), ("路由排序换打包键", 87, 67))
LOO_FACTOR = 0.7                              # 三项叠加后的贡献只剩单加时的约 0.7 倍
ACT_SAVED_MS, ACT_WAIT_MS = 227, 62           # 激活只算有效行：专家计算少 227，同一项的等待多 62
ACT_NET_MS = ACT_SAVED_MS - ACT_WAIT_MS       # 激活只算有效行那一拆（D39 起只在 eaten 出处里写，图上不画）
assert ACT_NET_MS == 165
IMBAL_S = (4.030, 3.589)                      # 负载摊平的随机路由诊断格比正常路由快 0.44 秒（代码上，只作量级）
assert abs(IMBAL_S[0] - IMBAL_S[1] - 0.44) < 0.005
IMBAL_NOW = (3.5505, 3.308)                   # 同样的诊断格到 代码上：约 0.24 秒（随机权重特有；真实权重下预计更小，没量）
assert abs(IMBAL_NOW[0] - IMBAL_NOW[1] - 0.24) < 0.005

# ── 三次「数对不上」──
EP4_FAKE = (4.756, 4.309)                     # 起点随切法变的随机初值下，EP4 看着快 9.4%
EP4_LOSS0 = 2.3e-2                            # 两格第 0 步 loss 就差这么多
EP4_TRUE = (4.226, 4.277)                     # 换跟切法无关的初值：第 0 步只差 1.4e-4，EP4 反而慢 1.2%
assert abs((EP4_FAKE[0] - EP4_FAKE[1]) / EP4_FAKE[0] * 100 - 9.4) < 0.05
assert abs((EP4_TRUE[1] - EP4_TRUE[0]) / EP4_TRUE[0] * 100 - 1.2) < 0.05
HOST_LOSS0 = 9.5e-7                           # 那台主机上同产物复跑三次不逐位，第 0 步 loss 就差约这么多
HOST_CLEAN = 6                                # 不在这台主机上的同产物复本全部逐位（6 组）
LEAVES = 133                                  # 逐叶按位指纹：第 0、1 步 133 个梯度叶子里只有一个不同
REDUCE_TOKENS = 8192                          # 那颗规约每设备对 8192 个 token 求和

# ── 还差多少：结构差 ──
STRUCT_RESID_S = 0.32                         # 两种折法之差（工作量构成不同），出处账本「残差」
assert abs(1142.67 * 0.4619 - 527.8) < 0.05   # 主线注意力运算量＝框架日志总量 1142.67 × 份额 46.19%；÷ 有效分子 1172.6 ≈ 45%
MAIN_ATTN_PCT = 45                            # 主线 Hy4 接近一半的有效计算在注意力核上（527.8 ÷ 1172.6；按框架日志总量算是 46%）
assert abs(527.8 / MAIN_TF * 100 - MAIN_ATTN_PCT) < 0.5
MAIN_ATTN_TFS = 450                           # 全注意力核约 450 TFLOP/s
FLASH_ATTN_TF = 158.33
FLASH_ATTN_PCT = round(FLASH_ATTN_TF / EFF_TF * 100)
assert FLASH_ATTN_PCT == 21

# ── A 主线上搬回来的一刀：两颗搬运核改发搬运，半层底座同作业（逐位），回填后预期，页首读数暂不改 ──
MAIN_DMA = (3.810, 3.773, 26.91)
assert abs((MAIN_DMA[0] - MAIN_DMA[1]) / MAIN_DMA[0] * 100 - 1.0) < 0.05
assert abs(26.64 / mfu(B5) - PERTF_B5) < 0.005 and abs(26.64 / mfu(B14) - PERTF_B14) < 0.005

# ── 人造完全均衡路由（诊断开关，只诊断、训练不能这么路由）：负载不均代价在随机权重下的上界 ──
# 第 t 个 token 选专家 (t + j·E/k) mod E，每个专家、每个专家分片收到的行数完全相等；top-k、排序、回放照旧。
# 随机权重、真实长图文、64 片、19 步取第 6–15 步中位；同作业对照。
BAL_STEP = (3.242, 2.853)                     # 生产路由 → 人造均衡（秒）
assert abs(mfu(BAL_STEP[0]) - 19.93) < 0.01 and abs(mfu(BAL_STEP[1]) - 22.65) < 0.01
BAL_PCT = round((BAL_STEP[0] - BAL_STEP[1]) / BAL_STEP[0] * 100, 1)
assert BAL_PCT == 12.0 and abs(BAL_STEP[0] - BAL_STEP[1] - 0.389) < 1e-9
BAL_LOAD = (2.34, 3.36, 1.00)                 # 最大负载比（最重专家分片 ÷ 均值）：生产路由第 0 步 2.34 → 第 18 步 3.36；均衡恒 1.00
BAL_OLD_S = 0.24                              # 早先那个随机路由近似诊断（IMBAL_NOW）只量出 0.24 秒
assert abs(IMBAL_NOW[0] - IMBAL_NOW[1] - BAL_OLD_S) < 0.005
# 拆账：TPU 0 的中位步（毫秒），(分项, 原合计, 原其中等待, 均衡合计, 均衡其中等待)；FSDP 暴露整项都是等待
BAL_MS = (3231.6, 2785.1)
BAL_WAIT = (831, 409)                         # 两边等待合计（出处取整到毫秒）
BAL_ITEMS = (
    ("MoE 派发", 237.5, 105.4, 127.6, 0.3),
    ("norm 同步点", 124.1, 110.7, 15.6, 1.5),        # 编译器合并的一条小参数梯度规约（4 个 norm scale ＋ 2 个超连接（iHC）混合权重 ＋ q norm），全网格，每步 18 次（F04 第 2 条）
    ("滑窗边界交换", 263.6, 119.8, 157.0, 13.2),
    ("MoE 专家", 846.6, 247.2, 791.7, 217.2),        # 等待几乎全是等专家权重收集
    ("FSDP 暴露", 173.3, 173.3, 127.2, 127.2),
)
BAL_REST = tuple(round(t - sum(it[k] for it in BAL_ITEMS), 1) for t, k in ((BAL_MS[0], 1), (BAL_MS[1], 3)))
BAL_REST_WAIT = tuple(round(w - sum(it[k] for it in BAL_ITEMS), 1) for w, k in ((BAL_WAIT[0], 2), (BAL_WAIT[1], 4)))
assert BAL_REST == (1586.5, 1566.0) and BAL_REST_WAIT == (74.6, 49.6), (BAL_REST, BAL_REST_WAIT)
BAL_DROP = int(BAL_MS[0] - BAL_MS[1] + 0.5)          # 446.5 → 447（出处口径）
BAL_WAIT_DROP = BAL_WAIT[0] - BAL_WAIT[1]
assert (BAL_DROP, BAL_WAIT_DROP) == (447, 422)
BAL_SYNC_DROP = tuple(int(it[1] - it[3] + 0.5) for it in BAL_ITEMS[:3])
assert BAL_SYNC_DROP == (110, 109, 107), BAL_SYNC_DROP              # 三个同步点各少约 110
assert all(abs((it[1] - it[3]) - (it[2] - it[4])) < 6 for it in BAL_ITEMS[:3])   # 少的几乎全是等待
BAL_EXP_WAIT = (247.2, 217.2)                 # 专家权重收集的等待：均衡后只少 30，基本不变
assert BAL_ITEMS[3][2:5:2] == BAL_EXP_WAIT and round(BAL_EXP_WAIT[0] - BAL_EXP_WAIT[1]) == 30
assert round(BAL_ITEMS[3][1] - BAL_ITEMS[3][3] - 30) == 25           # 专家那项少 55 里，计算只少 25
BAL_SWA_WAIT = (119.8, 13.2)                  # 滑窗等待：回扣 14.5「字节少 57 倍、交换耗时不降反升」
BAL_PEAK_GIB = 85.76
BAL_REAL_S = (2.90, 3.09)                     # 真实权重下（推断）：真实最大负载比按 1.2–1.5 估
BAL_REAL_PCT = (5, 11)                        # 比随机权重的 3.24 快约 5–11%（推断）
assert round((3.242 - BAL_REAL_S[1]) / 3.242 * 100) == 5 and round((3.242 - BAL_REAL_S[0]) / 3.242 * 100) == 11
# 摆匀以后再把专家权重收集的等待全藏住、滑窗残差拷贝去掉，仍在 25% 线之上（本课推导；profile 毫秒与日志步时混算、各项可能重叠，只作量级）
BAL_FLOOR_S = round(BAL_STEP[1] - BAL_EXP_WAIT[1] / 1000 - 0.023, 2)
assert BAL_FLOOR_S == 2.61 and BAL_FLOOR_S > LINE25

# ── 七刀之后的第八小步：分组大小改用排好序的专家号算（逐位）──
B15 = 3.237                                   # 两个复本 3.238 / 3.236，彼此逐位、和七刀终点 19 步逐位
B15_SINGLE = (3.632, 3.585)                   # 同代码单项：−1.3%（−47 毫秒）
assert round((B15_SINGLE[0] - B15_SINGLE[1]) / B15_SINGLE[0] * 100, 1) == 1.3
assert abs(mfu(B15) - 19.97) < 0.01 and round(per_tf_x(B15), 2) == 1.33
MAIN_SWITCHES = 10                            # 主线 Hy4 的 10 个取值／调度开关搬到 flash：都没有可用收益

# ── 显存：七刀终点离线编译，每设备 ──
MEM_TOTAL, MEM_PARAM, MEM_TEMP, MEM_HEAD, MEM_VIT_ACT = 85.22, 10.88, 74.34, 9.52, 15.81
assert abs(MEM_PARAM + MEM_TEMP - MEM_TOTAL) < 0.005
MEM_LIMIT, MEM_RESERVE = 94.74, 1.5          # 上限、留给运行时的一截（全课余量线 ＝ 93.24，同 topic08b_numbers）
assert round(MEM_LIMIT - MEM_TOTAL, 1) == 9.5 and round(MEM_HEAD, 1) == 9.5   # 讲义：离上限 9.5
assert round(MEM_LIMIT - MEM_RESERVE - MEM_TOTAL, 1) == 8.0                    # 讲义：离余量线约 8.0

# ── 口径对照（R23 图审）：同一刀、同一组诊断，两种读数各自的来历 ──
assert CUTS[0][1] == B7_BASE and B7_BASE != B5          # dma 图用同批基线复本 4.756；curve 一夜起点 4.760 是合成基线
assert round((B5 - B7) / B5 * 100, 1) == round((B7_BASE - B7) / B7_BASE * 100, 1) == 10.8
assert BAL_DROP == 447 and round((BAL_STEP[0] - BAL_STEP[1]) * 1000) == 389   # 447 ＝ profile 拆账；389 ＝ 日志步时同作业
assert abs(DMA_GAIN[0] - (B7_BASE - B7)) > 0.02          # 0.54 是 profile 两格差，不是步时差 0.512
assert round(B7_BASE - B7, 3) == 0.512 and round(B7_BASE - B7, 2) == 0.51     # 课件「整步同批少 0.512」、讲义「零点五一」
assert round(1172.6 / 3.865 / 1155 * 100, 2) == 26.27                          # 主线页首之后又一版 3.865 秒（长图文分子 1172.6）

# ── 缓冲为什么开 4 倍、不开 3 倍（14.1 折叠、讲义备答；12-06 D44 补）──
# 出处：私有出处台账 F05-A（缓冲倍数那份案例）。口径：第一级、64 片、每设备 8192 token；
# 指标＝每层「最重专家分片收到的行数 ÷ 均衡行数」，一步取所有层与设备最大，超过缓冲倍数就整步回放。随机权重。
RBF_THEORY = 1.014                            # 独立均匀路由：一步 128 分片 × 41 层取最大的 99.99% 分位
RBF_WIN_MED, RBF_WIN_MAX = 3.00, 3.34         # 读数窗口第 6–15 步，每步最重分片的中位、最大
RBF_WIN_OVER3 = (5, 10)                       # 10 步里 5 步超过 3 倍
RBF_80_MAX = 3.76                             # 80 步最大（第 25–30 步路由器塌缩）；4 倍下 80 步 0 回放
RBF_REPLAY_S = 8.2                            # 回放一步约多 8.2 秒
RBF_MEM = {4: 85.22, 3: 82.66, 2.5: 81.30, 2: 80.30}   # 离线显存 GiB；降倍数主要省显存
assert RBF_THEORY < 1.02 < RBF_WIN_MED < 3.0 + 0.01 and RBF_WIN_MAX > 3 and RBF_80_MAX < 4
assert RBF_MEM[4] == MEM_TOTAL and round(RBF_MEM[4] - RBF_MEM[2], 1) == 4.9
assert RBF_WIN_OVER3[0] * 2 == RBF_WIN_OVER3[1]            # 「约一半的步」

# ── 换真实权重之前：存档加载也先查白搬（第十四节末折叠、讲义备答；12-06 D44 补）──
# 出处：私有出处台账 F05-B（真实权重加载工具那次提交的说明）。64 片。
LOAD_WHOLE_S, LOAD_WHOLE_GIB = (105, 108), (51, 143)        # 存档一块覆盖整个数组：每台主机重复拉同一块
LOAD_RESHARD_S, LOAD_RESHARD_GIB = (12.6, 16.0), (14.6, 15.2)   # 按训练切法重排存档的块
LOAD_GRPC_S = (6.1, 9.4)                                     # 再换 gRPC 读
assert round(LOAD_WHOLE_GIB[0] / LOAD_RESHARD_GIB[0], 1) == 3.5 and int(LOAD_WHOLE_GIB[1] / LOAD_RESHARD_GIB[1]) == 9   # 约 3.5–9 倍（本课推导）
