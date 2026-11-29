# -*- coding: utf-8 -*-
r"""专题九 · 第九节 9.7「换成 FP32 梯度」的一张图。

fig8b-fp32g  回答：应要求把三处 BF16 梯度改回 FP32 以后，慢了多少、怎么拿回一部分？同一个调度后变换为什么在 BF16 配置上反而变慢？
             数字：topic08b_num_dsa3（FP32G、FP32G_MFU、SCHED_ON_BF16）；半层底座、长图文，同作业 24 步，第 12–21 步中位。
             刻意没画：开关名、运行库版本（公开课不写）；FP32 下其余没兑现的尝试（不钉核、RS 流水等）。
"""
import topic08_figfont  # noqa: F401
from topic03_draw import Fig, BL, OR, GR, RD, GY, INK, GY2, LINE, PU
Fig.BAND_KEEP_LINES = 0
import topic08b_num_dsa3 as D

W = 1400


def fig_fp32g():
    rows = D.FP32G
    a, b = D.SCHED_ON_BF16
    assert [round(v, 3) for _n, v in rows] == [3.865, 4.644, 4.354, 4.223] and (a, b) == (3.866, 4.541)
    f = Fig(W, "左边四根横条：BF16 梯度的现行配置一步 3.865 秒；三处梯度改回 FP32，4.644 秒；加调度后的重叠变换，4.354 秒；"
               "再把专家梯度规约改钉到小核 0，4.223 秒，有效 MFU %.2f%%，对只改三处那格逐位相同。右边：BF16 配置上单加这个变换，3.866 变 4.541 秒，反而慢 0.68 秒。" % D.FP32G_MFU)
    y0 = f.header("应要求改成 FP32 梯度：同一个调度变换，这边救回 0.29 秒，那边多花 0.68 秒",
                  "条长 ＝ 一步（秒），从 0 起画；左边一行一步、逐行叠加；右边是同一个变换单加在 BF16 配置上",
                  [(BL, "BF16 梯度"), (RD, "改回 FP32"), (GR, "在 FP32 上叠的改动"), (OR, "同一变换加在 BF16 上")])
    PH = 330
    py = f.panel(0, y0, W, PH, "半层底座、长图文，同作业 24 步（实测）", BL)
    X0, SC = 300, 100.0
    cols = [BL, RD, GR, GR]
    for i, ((name, v), col) in enumerate(zip(rows, cols)):
        yy = py + 56 + i * 58
        f.t(X0 - 14, yy + 22, name, INK, True, 15, "end")
        f.box(X0, yy, v * SC, 32, col, col, 3)
        lab = "%.3f 秒" % v
        if i == 1:
            lab += "（+%.2f）" % (v - rows[0][1])
        elif i >= 2:
            lab += "（%.2f）" % (v - rows[i - 1][1])
        if i == 3:
            lab += " · 有效 %.2f%%，逐位" % D.FP32G_MFU
        f.t(X0 + v * SC + 10, yy + 22, lab.replace("-", "−"), INK, True, 14)
    # 右：同一变换在 BF16 上
    XR, SR = 1080, 58.0
    f.t(XR - 80, py + 50, "BF16 配置上单加它", INK, True, 15)
    for j, (lab, v, col) in enumerate((("BF16", a, BL), ("＋变换", b, OR))):
        yy = py + 76 + j * 52
        f.t(XR - 12, yy + 22, lab, INK, True, 14, "end")
        f.box(XR, yy, v * SR, 30, col, col, 3)
        f.t(XR + v * SR + 8, yy + 21, "%.3f" % v, INK, True, 14)
    f.t(XR - 80, py + 196, "慢 %.2f 秒（逐位）：规约早早占住小核，" % (b - a), RD, True, 14)
    f.t(XR - 80, py + 218, "重收专家权重只能排在它后面", RD, True, 14)
    f._pan = None
    yb = f.band(py + PH + 20, "ok", "调度变换挑配置；换了配置，连原来不生效的开关也要重新判", [])
    yb = f.src(yb + 10,
               "BF16 起点是页首 3.923 秒那一版之后的下一版推荐配置（再加按文档对齐的上下文并行重排和数据布局拷贝交回主核），同一份长图文数据；第十节那个改回慢约 6.6% 是定稿那一份。实测（作者私有调优记录，半层底座、长图文，每批同作业比，第 12–21 步中位）：BF16 现行配置 3.865 秒（有效 26.27%）；三处梯度全改 FP32 4.644 秒；叠调度后的重叠变换 4.354 秒（三个作业 4.351–4.359）；再把专家梯度规约改钉小核 0，4.223／4.228 秒（两个作业），24 步 loss 与梯度范数对只改三处那格逐位相同。",
               "实测：同一变换单加在 BF16 配置上 3.866 → 4.541 秒，逐位；BF16 时专家梯度规约两颗小核都占，同样挡住反向重收专家权重（多露约 272 毫秒）。FP32 下规约被一个早先的钉核开关钉在小核 1，跟重收专家权重同一条队（新露约 196 毫秒）；改钉小核 0 后降到约 105 毫秒。",
               "📌 FP32 只管跨设备的求和和结果：每个设备按专家算权重梯度的核输出仍是 BF16（核内 FP32 累加）。128 片全量正常步 93.17 GiB，离余量线只剩 0.07 GiB，交付前要量实机峰值。")
    f.save("fig8b-fp32g.svg", yb + 14)


if __name__ == "__main__":
    fig_fp32g()
