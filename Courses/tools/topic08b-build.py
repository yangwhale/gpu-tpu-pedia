import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
# -*- coding: utf-8 -*-
"""专题九 · GPU→TPU 训练性能优化 —— 教材（课件）。

════════════════════════════════════════════════════════════════
为什么有这一讲
════════════════════════════════════════════════════════════════
专题八「跑得准」证明了搬过来训的是同一个模型；这一讲是同一个项目、同一套方法的第二步：让它跑快。
（以后还有「跑得稳」。）专题七讲的是怎么用工具看穿一个假提速；这一讲讲真提速从哪来、为什么有的改动不兑现。

════════════════════════════════════════════════════════════════
一句话主线
════════════════════════════════════════════════════════════════
    步时由最长的那条依赖链决定。先把数量准，再找到这条链、砍它；砍完它会搬家，再找。
    （讲义里收成一句：不在关键路径上的，省了也白省。）

    开场  先定基调：难在条件上（32K ＋ 文档掩码、上下文并行 8 每设备 4096 token、Muon）→ 常用手段用不上 → 只能一点点抠
          发现大列表（按编年史排）→ 编年史全图：三段底座、站 0 到站 27（定稿 12.743 → 4.116 秒）；定稿之后三步到 3.868 秒（30 步口径）在开篇总览图里
    一  工具：MFU 是个比值；步时 ＝ 在算 ＋ 在等 ＋ 空闲；师傅和小工；藏住与露出；关键路径（解剖样本取站 13）
    二  工具：先把数量准：有效分子；同一分配的噪声尺子
    三  第一段（20 层底座）站 0–12：字节 → 排法与优化器 → 小核队列 → 照参照分工；衔接①换半层底座
    四  半层底座起点：拿参照比，差在条件不在模型
    五  站 13：找关键路径：该省 578 毫秒，步时只快 148 毫秒
    六  站 14（及站 16 的前身）：链卡在链路上；梯度 BF16 ＋ 两个开关；「一加一大于二」先查口径
    七  站 15：同样的活，排法不同（屏障、融合核反慢）
    八  旁线：编译器和运行库会变
    九  衔接② ＋ 站 17–27（长文）：刀重新排名；优化器白搬 FP32 主权重；少重算一步与收集露出；最后三站精度修正，定稿 4.116 秒；
        11.4 定稿后回头查那颗融合核：层调度器按「报了耗时的核」给通信配搭档，报了就把完成点钉过去（不报 −3.8%；正路是照实报 ＋ 门槛 3 ms）
        11.5 编译时间：Python 循环被 trace 展开，改 JAX 循环 / 批量 / 视觉塔 scan，128 片一格 25 分钟 → 两分半
    十  关卡：准入（竞争的开关 × 次数；初始化；强制舍入；定稿后 300 步数值验证）
    十一  旁线：稀疏注意力核（公开 Hy4 的 DSA）：训练里省的是乘法不是读 KV → 块稀疏一块都跳不掉（100%）→ 几个 query 拼单的并集 ＝ 一次 MoE
          → 照专家并行学分工（小工搬、师傅算、账本先算好）→ 29 轮迭代 → 单层 32K 快 1.29／1.61 倍、256K 5.9／8.2 倍 → 坦白：整层代理里被通信吃掉
    十二  旁线续：稀疏核进了整模型：四个长度一套配置 → 排先后用真实依赖 → 梯度别靠浮点相等定位 → 异步写要等写完
          → 扁平层结构为什么慢 → 小核先进先出链与调度的边界 → 冲 3 倍的预算
    十三  旁线续：冲 3 倍（先摆账 → dKV 4 槽 → top-k 两刀 → 两个开关先撤回 → profile 取的是最轻的那颗 → 链路上限与排队 → 根因查清 2.60 倍 → 三处小项 2.64 倍、跨层预取不采用 → 放大）
    十四  换一个模型：一夜七刀（公开的 Hy4 flash，12-06 补；源在 topic08b_deck_flash.py）
    十五  拿回去用（七步查法）
    （12-06 起：第十四节压成三小节，第十六节新加，拿回去用改为第七节；DSA 三节的源在 topic08b_deck_dsa.py）

数据源：作者私有的编年史总表（站号、对上一步、两个衔接点都以它为准）。

暗线：① 每个数先问口径；② 不在关键路径上的，省了也白省；③ 看产物，不看名字；④ 换了条件就要重测。
主比方：沿用专题五的工坊 —— 主核（TensorCore）是师傅，小核（SparseCore）是跑腿的小工。

════════════════════════════════════════════════════════════════
数字从哪来
════════════════════════════════════════════════════════════════
全部来自本课程作者的一次真实调优：公开的 Hy4（多模态 MoE，770B 总参、49B 激活；结构以 Hugging Face 模型卡为准：https://huggingface.co/tencent/Hy4），在 64 片 TPU v7x（4x4x4，128 个设备）上、用 20 层底座和半层底座（半层底座每个设备每层的负担跟 128 片全量一样）。
训练配方（32K ＋ 上下文并行 8、每设备 4096 token、Muon、精度开关）是这次项目自己的；切片规模照写（64 片、128 片，片＝一颗 v7x 芯片）；不写客户名、不写训练方、不推测生产规模。
常数在 topic08b_numbers.py；原始出处（哪份日志、哪份 profile）记在作者的私有出处台账。参照用公开的 DeepSeek V3。
⛔ 公开仓库闸门：不写内部链接、客户（模型名只写「公开的 Hy4」并引模型卡，不写训练方与客户关系）、人名、内部基础设施、内部源码、芯片数；源码本身也公开，见文件末尾的禁词兜底。
⚠️ 公开版模型卡的注意力带一个稀疏索引器（Gated DSA）；我们测的训练配置没有它，讲结构时别混。
"""
import glob
import io
import os
import re

import topic03_page as P
import topic08b_numbers as N
import course_ai_trainer as AIT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "WebPages", "topic-09.html")
OUT_DIR = os.path.join(HERE, "..", "WebPages")

head = P.make_head(
    "专题九 · GPU→TPU 训练性能优化",
    "GPU→TPU 训练性能优化 · 不在关键路径上的，省了也白省",
    "公开的 Hy4（770B 总参、49B 激活的多模态 MoE），32K、上下文并行 8、用 Muon，在 64 片 TPU v7x 上从 20 层 12.9 秒（原始代码）优化到层数翻倍的 39 层 3.9 秒，有效 MFU 4.3% → 25.9%（按生产图像比例的长图文数据）；再给稀疏注意力手写一颗核，256K 整模型同作业对稠密快 2.60 倍。每一刀：看到什么瓶颈、怎么判断的、做了什么、快了多少。",
    "topic-09.html")
head += """
<style>
.lecbtn { display:inline-block; margin-left:14px; font-size:13px; padding:4px 12px; border-radius:14px;
          background:#fff; border:1px solid var(--line); color:var(--blue); text-decoration:none }
.lecbtn:hover { background:var(--blue-l); border-color:var(--blue) }
.qz9 ol { padding-left:2.2em; margin:6px 0 }
table.t9 { border-collapse:collapse; margin:12px 0; font-size:15px }
table.t9 td, table.t9 th { padding:6px 12px; border-bottom:1px solid #e8eaed; text-align:left; vertical-align:top }
table.t9 th { color:var(--gray); font-weight:600 }
table.t9.mini { font-size:16.5px }
table.t9.mini th { text-transform:none; letter-spacing:0 }
table.t9.mini caption { caption-side:top; text-align:left; font-weight:700; color:var(--ink); padding:0 0 6px }
table.t9 td:first-child{min-width:5.5em}
p.deept{font-weight:600;margin:16px 0 4px;color:var(--ink)}
p.deept b{color:var(--blue)}
p.bridge { color:var(--gray); border-left:3px solid var(--line); padding-left:12px }
.hardbox ol.hardlist{margin:4px 0 8px;padding-left:1.6em;font-size:15px;line-height:1.7}
p.station{font-size:14px;color:#174ea6;background:var(--blue-l);border-radius:8px;padding:4px 12px;display:inline-block;margin:6px 0 2px}
.foundbox{border:2px solid var(--blue);border-radius:12px;padding:10px 18px 6px;margin:18px 0 6px;background:#fff}
.foundbox .ft{font-size:21px;font-weight:700;color:var(--blue)}
.foundbox .fsub{color:var(--gray);margin:2px 0 4px;font-size:14.5px;line-height:1.6}
table.ftab{width:100%;font-size:14px;margin:2px 0 4px}
table.ftab td{padding-top:1px;padding-bottom:1px;line-height:1.4}
table.ftab th{padding-top:2px;padding-bottom:2px}
table.ftab td.fimp{color:var(--ink);font-size:13.5px}
table.ftab td:last-child{white-space:nowrap}
table.ftab tr.fgrp td{background:var(--blue-l);padding:1px 12px;border-bottom:none;font-size:13.5px}
table.ftab tr.fgrp span{color:var(--gray);font-size:13px}
.foundbox .fnote{font-size:13px;color:var(--gray);margin:2px 0;line-height:1.5}
.foundbox .fbridge{font-weight:600;margin:2px 0 4px}
.fcard{border:2px solid var(--line);border-radius:12px;padding:12px 18px;margin:16px 0;background:#fff;max-width:900px}
.fcard .ff{font-size:26px;font-weight:700;text-align:center;margin:4px 0 2px}
.fcard .fs{text-align:center;color:var(--gray);font-size:14px;margin:0 0 8px}
body.figonly section .note:not(.vocab), body.figonly section p.bridge, body.figonly section .fcard, body.figonly section p.trail-t{display:block !important}
.trail{display:flex;align-items:stretch;margin:14px 0 22px}
.trail .st{flex:1 1 0;min-width:0;border:1px solid var(--line);border-radius:10px;padding:7px 9px 8px;background:#fff}
.trail .st.end{border:2px solid #188038}
.trail .ar{flex:0 0 16px;display:flex;align-items:center;justify-content:center;color:var(--gray);font-size:13px}
.trail .tq{font-size:12.5px;color:var(--gray);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.trail .tk{font-size:20px;font-weight:700;color:#c5221f;line-height:1.25;margin:3px 0 2px;white-space:nowrap}
.trail .st.end .tk{color:#188038}
.trail .tw{font-size:12.5px;line-height:1.45}
.trail-t{font-size:14px;color:var(--gray);margin:16px 0 0}
.hero:before{opacity:.12 !important}
.hook{max-width:820px}
.kcards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 12px;max-width:1240px}
.kc{border-radius:14px;padding:16px 18px 14px;border:1px solid transparent}
.kc .kn{font-size:30px;font-weight:800;line-height:1.15;white-space:nowrap}
.kc .ks{font-size:14.5px;color:var(--ink);margin-top:6px;line-height:1.45}
.kc.kb{background:var(--blue-l);border-color:#aecbfa}.kc.kb .kn{color:var(--blue-d)}
.kc.kg{background:var(--green-l);border-color:#a8dab5}.kc.kg .kn{color:#137333}
.kc.ky{background:var(--yellow-l);border-color:#fdd663}.kc.ky .kn{color:#b06000}
.kcards.sm{grid-template-columns:repeat(auto-fit,minmax(220px,1fr));margin:12px 0}
.kcards.sm .kn{font-size:24px}
.kc.kr{background:var(--red-l);border-color:#f6aea9}.kc.kr .kn{color:#c5221f}
.kc.kp{background:#f3e8fd;border-color:#d7aefb}.kc.kp .kn{color:#8430ce}
.cchips{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 12px}
.cchips span{font-size:14px;padding:4px 12px;border-radius:999px;background:#fff;border:1px solid var(--line);color:var(--gray)}
p.kline{font-size:26px;font-weight:700;color:var(--red);margin:10px 0 6px}
p.kwho{font-size:14.5px;color:var(--gray);margin:2px 0 8px}
.tgood .trail .tk{color:#1a73e8}
.tgood .trail .st.end .tk{color:#188038}
.extband{margin:56px 0 8px;padding:14px 22px;border-top:3px solid #9aa0a6;border-bottom:1px solid #dadce0;background:#f8f9fa;color:#5f6368;font-size:17px}
.extband b{color:#3c4043;font-size:20px}
#s八 .badge,#s九 .badge,#s十 .badge,#s十一 .badge,#s十二 .badge,#s十三 .badge,#s十四 .badge,#s十五 .badge,#s十六 .badge{background:#9aa0a6 !important}
.sixcard{border:2px solid var(--blue);border-radius:14px;padding:16px 26px 12px;margin:18px 0;max-width:1180px;background:#fff}
.sixcard .sixt{font-size:22px;font-weight:700;color:var(--blue);margin-bottom:8px}
.sixcard .sixrow{display:flex;gap:14px;align-items:baseline;padding:7px 0;border-bottom:1px solid #eef0f2;font-size:20px;line-height:1.5}
.sixcard .sixn{flex:0 0 1.6em;font-weight:700;color:var(--gray)}
.sixcard .sixh{flex:0 0 8.5em;font-weight:700}
.sixcard .sixend{font-size:30px;font-weight:700;text-align:center;margin:16px 0 6px;color:#c5221f}
</style>"""
from course_narrow_css import CSS as _NARROW_CSS   # noqa: E402
head += "<style>" + _NARROW_CSS + "</style>\n"
# 动画照专题八的版式（topic08-build.py）：视频按容器宽缩放，不撑破页面；截图同理
head += "<style>figure.fwide > video { display:block; width:auto; max-width:min(100%, 1240px); max-height:calc(100vh - 150px); margin:0 auto; border-radius:8px }\nfigure.fwide:has(> video) > figcaption { max-width:1240px; margin-left:auto; margin-right:auto }\nfigure.shot > img { display:block; max-width:min(100%, 1400px); margin:0 auto }</style>\n"

SECTIONS = [
    ("s一", "一", "一步的时间去哪了"),
    ("s二", "二", "先把数量准：分子、尺子、测量陷阱"),
    ("s三", "三", "第一段：20 层底座，12.7 秒到 2.7 秒"),
    ("s八", "四", "拿参照比：差在条件，不在模型"),
    ("s五", "五", "找关键路径：该省 578 毫秒，只快 148 毫秒"),
    ("s九", "六", "关键路径卡在哪：链路、排队，和一加一大于二"),
    ("s四", "七", "同样的活，排法不同：调度"),
    ("s十", "八", "编译器和运行库会变"),
    ("s十一", "九", "换到长文：刀要重新排名"),
    ("s十二", "十", "快了，还是同一个模型吗：准入"),
    ("s六", "十一", "稀疏注意力核：把挑中的 key 当成 MoE 来算"),
    ("s十四", "十二", "稀疏核进了整模型：先后和正确靠什么保证"),
    ("s十五", "十三", "拿回去用"),
]


def sec(sid, num, title):
    return ('<section id="%s"><div class="wrap"><div class="stn"><span class="badge">第 %s 节</span>'
            '<h2>%s</h2></div>' % (sid, num, title))


_CN = "零一二三四五六七八九十"


def _cn(n):
    return _CN[n] if n <= 10 else "十" + (_CN[n - 10] if n > 10 else "")


def nsec(n, title):
    """按阿拉伯数字给节号（12-07 起新写的节头用它，免得跟按旧节号改指针的脚本打架）。"""
    return sec("s" + _cn(n), _cn(n), title)


def kcards(cards, cls="sm"):
    """一排彩色数字卡（12-07 首屏起）：cards ＝ [(颜色 kb/kg/ky/kp/kr, 大字, 一行小字), …]。"""
    return ('\n  <div class="kcards %s">' % cls + "".join('<div class="kc %s"><div class="kn">%s</div><div class="ks">%s</div></div>' % c for c in cards) + '</div>\n')


def quiz(q, a):
    return ('<details class="foldfig"><summary><b>考考自己</b>：%s</summary><p>%s</p></details>' % (q, a))


def trail(title, steps):
    out = ['\n  <p class="trail-t">%s</p>\n  <div class="trail">' % title]
    for i, (q, k, w) in enumerate(steps):
        if i:
            out.append('<div class="ar">→</div>')
        cls = "st end" if i == len(steps) - 1 else "st"
        out.append('<div class="%s"><div class="tq">%s</div><div class="tk">%s</div><div class="tw">%s</div></div>' % (cls, q, k, w))
    out.append('</div>\n')
    return "".join(out)


def fold(title, inner):
    """把一张细表收进折叠（照专题八：台上只放骨架，细节进折叠）。"""
    return '<details class="foldfig"><summary><b>%s</b></summary>\n%s\n</details>\n' % (title, inner)


def mini(tid, cap, hdr, rows, srcs):
    th = "".join("<th>%s</th>" % h for h in hdr)
    tr = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r) for r in rows)
    src = "".join("<p>%s</p>" % x for x in srcs)
    return ('\n  <table class="t9 mini" id="%s"><caption>%s</caption><thead><tr>%s</tr></thead><tbody>%s</tbody></table>\n'
            '  <details class="figsrc"><summary>出处与口径</summary>%s</details>\n' % (tid, cap, th, tr, src))


HARD = ("""
<div class="wrap">
<div class="foundbox hardbox" id="hard">
  <div class="ft">先定基调：这个模型难在条件上</div>
  <p class="fsub">慢，主要不是结构慢（第八节，延伸阅读），是三条条件定死了：</p>
  <ol class="hardlist">
    <li><b>32K 长上下文、带文档掩码</b> → 注意力算得多又不规整；短序列配方用不上。</li>
    <li><b>上下文并行 8，每设备只有 4096 token</b> → 计算量小，每层却得把专家权重收一遍，通信盖不住；加大每卡 batch 被项目定死。</li>
    <li><b>Muon 优化器</b> → 每步要跨卡搬动量做正交化。</li>
  </ol>
  <details class="foldfig"><summary><b>常用的五种提速手段为什么用不上</b>：加大 batch、短序列、换回 AdamW、FP8、权重留到反向，各自量过的代价</summary>
  <table class="t9 ftab"><thead><tr><th>常用的提速手段</th><th>为什么用不上</th><th>量过的代价</th></tr></thead><tbody>
  <tr><td>加大每卡 batch</td><td class="fimp">每颗芯片的 token 数被项目定在 8192（＝ 2 个设备 × 4096）</td><td>每芯 token 8192 放到 24576，有效 MFU 涨约一半（＋8.5 个点，从 17.4% 起；另一份配方上量的）</td></tr>
  <tr><td>短序列配方（4K、不开上下文并行）</td><td class="fimp">32K 和上下文并行 8 本身就是条件</td><td>每芯 token 相同，4K 换成 32K ＋ 上下文并行 8：步时 1.133 → 2.198 秒（另一份配方上量的；第八节阶梯上同一项 ×1.41，两格配置不同）</td></tr>
  <tr><td>换回 AdamW</td><td class="fimp">优化器本身就是条件</td><td>Muon 换回 AdamW，步时 −9.5%（另一格配置上量的）</td></tr>
  <tr><td>FP8</td><td class="fimp">改数值精度，要单独拍板，没批</td><td>公开模型的阶梯上 FP8 改 BF16 慢 ×1.34；本模型没量过</td></tr>
  <tr><td>收好的专家权重留到反向，不再收第二次</td><td class="fimp">放不下：每层每设备两 GiB 出头，半层底座 38 层约 81 GiB，叠在现有峰值上放不下（整块显存 94.74 GiB）</td><td>半层底座上约 81 GiB／设备（8 层实测折算，推断）</td></tr>
  </tbody></table>
  <p class="fnote">这几行代价量在不同的配置上（有的是一份参照配方一步步退到本讲条件的阶梯），只看方向和大小，不要互相比。</p>
  </details>
  <p class="fbridge">没有一刀翻倍的现成手段，只能一点点往前抠。</p>
</div>
</div>
""")

HERO = '''
</head>
<body>

<div class="hero"><div class="wrap">
  <div class="crumb"><a href="index.html">现代 AI 加速器 GPU / TPU 系统课程</a> ／ 深入 ／ 专题九
    ／ <b>GPU→TPU 训练性能优化</b>
    <a class="lecbtn" href="topic-09-lecture.html">📝 讲义（授课稿）</a></div>
  <h1>GPU→TPU 训练性能优化</h1>
  <div class="kcards">
    <div class="kc kb"><div class="kn">12.9 s → 3.9 s</div><div class="ks">一步的步时（20 层 → 层数翻倍的 39 层）</div></div>
    <div class="kc kg"><div class="kn">4.3% → 25.9%</div><div class="ks">有效 MFU（只数模型真正要的计算）</div></div>
    <div class="kc ky"><div class="kn">差 9 倍</div><div class="ks">中途一步：实测 5.31 s，按峰值只要 0.58 s</div></div>
    <div class="kc kp"><div class="kn">5.9× → 2.6×</div><div class="ks">高潮：手写稀疏注意力核，单层 → 整模型（256K）</div></div>
  </div>
  <div class="cchips"><span>公开的 Hy4 · 770B 总参 / 49B 激活</span><span>64 片 TPU v7x</span><span>每设备 4096 token</span><span>Muon 优化器</span></div>
  <p class="kline">不在关键路径上的，省了也白省。</p>
  <p class="kwho">🎯 给要把训练从 GPU 搬到 TPU 上调性能的工程师 · 听完能照七步查一个慢训练</p>
''' + fold('口径怎么算：这几个数量在哪、跟谁比', '''  <p>步时与有效 MFU 量在按生产图像比例的长图文上：20 层底座原始代码 12.9 秒、4.3%，优化到层数翻倍的 39 层 3.9 秒、25.9%；编年史前两段量在短文上（第三节）。MFU 都是「有效 MFU」：只数模型真正需要的计算（第二节）。编译约 25 分钟 → 3 分钟。</p>
  <p>差 9 倍：半层底座、短文上那一步实测 5.31 秒，有用的计算按每设备峰值 1155 TFLOP/s 只要 0.58 秒（第一节）。</p>
  <p>稀疏核：同系列一个 32 头配置；单层 256K 快 5.9 倍是一个分片的单测（前向＋反向，不含跨卡收 KV），整模型 256K 同作业对稠密快 2.60 倍（第六节）。同一套查法换到 Hy4 flash（激活约 12B），一夜 4.76 → 3.24 秒（随机权重，只看相对；延伸阅读第十六节）。</p>
  <p>另两条：先把数量准，短文上两种口径差近一倍，同作业尺子 0.002 秒、跨作业 0.018 秒（第二节）；主核在等，先看小工闲不闲，账上的「等通信」也可能是在等最忙的那颗设备（第四到六节）。</p>''') + '''
  <div class="chips">
    <span class="chip">前置 <b>专题二</b>（TensorCore、SparseCore，本讲叫主核、小核）、<b>专题五</b>（FSDP、all-gather）、<b>专题七</b>（MFU、读一条通信）、<b>专题八</b>（尺子）</span>
    <span class="chip">口径 <b>截至 2026-12-07</b></span>
    <span class="chip">⏱ <b>一次课，约 60 分钟</b></span>
  </div>
  <p class="author">课程作者　<b>Chris Yang</b><span class="sep">·</span>Google Cloud
    AI Infra 架构师</p>
</div></div>

<div class="wrap" id="overview">
__FIG_CURVE__
</div>
<div class="wrap">
''' + fold('本讲的模型：公开的 Hy4（78 层，每层 256 个专家挑 8 个；展开看规格）', '''  <table class="t9" id="tab-model"><thead><tr><th colspan="2">本讲的模型：公开的 Hy4（<a href="https://huggingface.co/tencent/Hy4">模型卡</a>）</th></tr></thead><tbody>
  <tr><td>参数</td><td>语言主干总参 770B，每个 token 激活 49B（另有视觉塔 1.23B）</td></tr>
  <tr><td>层</td><td>78 层：第 1 层是稠密 FFN，其余 77 层是 MoE</td></tr>
  <tr><td>MoE</td><td>每层 256 个路由专家 ＋ 1 个共享专家，每个 token 挑 8 个；专家中间维 2048</td></tr>
  <tr><td>宽度</td><td>隐藏维 6144；残差用 4 路超连接（iHC，一层里同时传 4 条残差流）</td></tr>
  <tr><td>注意力</td><td>MLA（多头潜变量注意力）64 头，q 压缩到 2048 维、kv 压缩到 512 维</td></tr>
  <tr><td>视觉塔</td><td>40 层、隐藏维 1536</td></tr>
  </tbody></table>''') + '''
''' + fold('这一讲的训练配置跟模型卡有什么不同', '''  <p>公开版的注意力还带一个稀疏索引器（Gated DSA，每个 token 只挑 2048 个位置看）；这一讲测的训练配置没有它，注意力是按文档掩码的满因果。训练配方（32K、上下文并行 8、每设备 4096 token、Muon、精度开关）和切片规模是这次项目自己的，不来自模型卡。</p>''') + '''
</div>
<div class="wrap" id="gloss">
  <p>先说两个词：一段文字切成的一小块（大约一个词）叫 <b>token</b>；模型里有很多组<b>「专家」</b>权重，每个 token 只挑几位专家来算，这就是 <b>MoE</b>。</p>
  <p>再记三个词：<b>设备</b>（一颗 v7x 芯片里有两个）；<b>主核＝师傅</b>，做正活；<b>小核＝小工</b>，跑通信和杂活。</p>
  <p>还有五个全讲都用的：<b>底座</b>，砍掉一部分层的测试版模型（20 层底座、半层底座）；<b>作业／格</b>，一次申请到一批机器、连着跑一串配置叫一个作业，里面每个配置叫一格；<b>profile</b>，给芯片录的工作记录，每一小段时间在干什么；<b>BF16／FP32</b>，一个数用 16 位还是 32 位存，位数少搬得快、没那么准（FP8 更少）；<b>站 N</b>，编年史里第 N 个改动。</p>
  <details class="foldfig"><summary><b>先认几个词</b>：底座、作业与格、三份数据、发起与完成点、关键路径、kernel……</summary>
  <table class="t9"><thead><tr><th colspan="2">先认几个词（全讲都用；工坊比方接专题五）</th></tr></thead><tbody>
  <tr><td><b>设备</b></td><td>v7x 一颗芯片里有两个设备；后面说「每设备」都指它。框架把每块晶粒当一个设备，所以「每设备」约等于 GPU 一颗晶粒（B200 一张卡两颗晶粒，算一个 GPU，比的时候差一倍）</td></tr>
  <tr><td><b>主核 ＝ 师傅</b></td><td>每个设备一个，做矩阵乘、注意力这些正活（TensorCore）</td></tr>
  <tr><td><b>小核 ＝ 小工</b></td><td>每个设备两颗（SparseCore），本职是稀疏计算；编译器可以把设备之间的通信交给它跑（「跑腿」），它也做 token 收发、数据搬运这类杂活。专题五里小工泛指网络；这里落到具体跑腿的人，小核，他们走的路才是芯片间链路</td></tr>
  <tr><td><b>藏住 ／ 露出</b></td><td>通信跑的时候主核有别的活干，不花步时 ／ 主核停下来干等，算进步时</td></tr>
  <tr><td><b>作业 ／ 格</b></td><td>作业：一次申请到同一批机器、连着跑一串配置；格：作业里的一个配置，连跑若干步取平均。比收益尽量放在同一个作业里（第二节）</td></tr>
  <tr><td><b>缓冲倍数</b></td><td>按「token 平均分给各专家」算出每个专家收多少，再预留几倍的空位；装不下的那一步整步重跑一次，叫回放</td></tr>
  <tr><td><b>20 层底座 ／ 半层底座</b></td><td>调优用的两个缩小版测试配置：20 层底座只留前 20 层；半层底座留 39 层主干、20 层视觉塔，加 MTP 头（多预测一个 token 的附加输出层），每个设备的参数和每层的计算跟 128 片全量（78 层）一样（3.3）</td></tr>
  <tr><td><b>短文 ／ 长文 ／ 长图文</b></td><td>三份数据：短文一行 32K 拼几十篇短文档（第一、二段）；长文以文字为主、一行基本一整篇（第三段，也是开篇曲线的第三段）；长图文按生产图像比例，一行基本一整篇，页首的数都量在它上面</td></tr>
  </tbody></table>
  
  <table class="t9"><tbody>
  <tr><td><b>FSDP</b></td><td>设备网格上的一个轴：参数沿它切开、用前 all-gather、梯度 reduce-scatter；没有 PyTorch FSDP 的「单元」概念；收集默认什么时候发由编译器排（框架里有手写预取的选项，本讲试过反而慢）</td></tr>
  <tr><td><b>MoE、专家</b></td><td>每层有很多组「专家」权重，每个 token 只挑几组来算</td></tr>
  <tr><td><b>切片规模</b></td><td>64 片排成 4x4x4，共 128 个设备；参照模型用公开的 DeepSeek V3（第八节）；半层底座激活跟全量不一样（3.3）</td></tr>
  <tr><td><b>all-gather ／ reduce-scatter</b></td><td>把分在各设备上的权重收齐 ／ 把大家的梯度加起来、每人只留自己那一份</td></tr>
  <tr><td><b>token 收发</b></td><td>专家分散在各个设备上，token 要送到它挑中的专家那里、算完再收回来；本讲的做法是沿上下文并行那一维先把 token 收齐（all-gather），算完再规约回去（reduce-scatter）</td></tr>
  <tr><td><b>all-to-all</b></td><td>每个设备把自己那份切成几块、分给所有人；本讲里主要是优化器给权重换切法时用</td></tr>
  <tr><td><b>上下文并行 8</b></td><td>一行 32K 的序列切成 8 段，分给 8 个设备一起算注意力；所以每个设备只有 4096 个 token。64 片 v7x 是 128 个设备，排成 FSDP 16 × 上下文并行 8。本讲是把 K/V（MLA 下是潜变量）沿这一维 all-gather 齐，不是环形 p2p</td></tr>
  <tr><td><b>发起、完成点、括号</b></td><td>通信从哪开始跑、主核走到哪必须等它跑完、两点之间夹着的主核计算；profile 里叫 *-start ／ *-done，停在 done 上就是露出（专题七说完成点就是要用数据的地方，那是理想情况；调度器排的可能更早）（相当于 GPU 上异步发起通信、再让计算流等它）；见 1.3</td></tr>
  <tr><td><b>关键路径</b></td><td>从主核停下来等的那一刻往回追，谁等谁串起来最长的那条；它决定步时</td></tr>
  <tr><td><b>token 排序</b></td><td>把要去同一个专家的 token 排到一起，才好成批送过去、成批算</td></tr>
  <tr><td><b>屏障</b></td><td>只规定先后、不改任何数值的一道限制（第四节）</td></tr>
  <tr><td><b>切片</b></td><td>一组用高速链路连在一起、一起训练的 TPU 芯片</td></tr>
  <tr><td><b>kernel（核）</b></td><td>编好的一段计算程序，例如注意力 kernel、融合 kernel；跟「主核、小核」这两颗硬件不是一回事</td></tr>
  <tr><td><b>编出来的程序</b></td><td>TPU 上一整步先由编译器编成一份程序再上卡跑；所以不上卡也能离线比两份程序是否一样（编译产物）</td></tr>
  <tr><td><b>重算</b></td><td>前向不存中间结果，反向时再算一遍：用计算换显存</td></tr>
  <tr><td><b>在飞</b></td><td>已经发起、还没跑完的通信；「同时在飞限 2 条」就是同一时刻最多两条在跑</td></tr>
  </tbody></table>
  </details>
</div>
''' + HARD + '''
<div class="wrap">
</div>
'''


# ── 开场「我们发现了什么」大列表（照专题八：只报现象和数，不报答案；在哪讲写节号）──
def _frow(what, effect, where):
    # 「在哪讲」一列链到那一节（照专题八 _frow）；节号从「第X节」取
    _m = re.match(r"第([一二三四五六七八九十]+)节", where)
    assert _m, "大表「在哪讲」要以「第X节」开头：%s" % where
    return '<tr><td>%s</td><td class="fimp">%s</td><td><a href="#s%s">%s</a></td></tr>\n' % (what, effect, _m.group(1), where)


def _fgrp(title, n):
    return '<tr class="fgrp"><td colspan="3"><b>%s</b>　<span>%d 处</span></td></tr>\n' % (title, n)


_FOUND_ROWS = [
    ("先把数量准（全程都用）", [
        ("公开模型同条件一格：静态口径 18.64%，有效口径 10.30%", "「别人 49%、我们 11%」不等于慢四倍", "第二节"),
        ("四格共五条空操作开关，编出来跟对照一模一样", "连对照 5 格 5.309–5.311 秒，差 0.04%：性能的尺子", "第二节"),
    ]),
    ("第一段 · 20 层底座", [
        ("原样跑，一步 12.743 秒", "主核 59.3% 在等；反向一层等 246 毫秒、专家矩阵乘 63", "第三节 · 站 0"),
        ("注意力反向跳块，少算约 340 毫秒", "步时只快 78 毫秒（同作业对照 3.574 秒）", "第四节 · 站 8"),
    ]),
    ("第二段 · 半层底座，短文", [
        ("只录一颗芯片，读出注意力核「每单位运算慢 2.3 倍」", "那颗算了 66 个子块，对方只有 8 个", "第五节 · 5.1"),
        ("滤掉长文档，按块数推该省约 578 毫秒", "只快 148 毫秒（2.7%）", "第五节 · 站 13"),
        ("专家权重收发：一颗还是两颗小核、FP32 还是 BF16", "都是每设备约 186 GB/s；两颗一起收反而慢 1.2%", "第九节"),
        ("梯度 BF16 单测 6.5%、一组开关 5.7%", "三样合开快 16.9%：一加一大于二？", "第九节 · 站 14"),
        ("一道只改先后的屏障", "快 6.9%（跨作业），小核的活一点没少", "第四节 · 站 15"),
        ("一段计算融成一个 kernel，省约 183 毫秒", "一步反而慢约 107 毫秒", "第四节 · 4.4"),
    ]),
    ("旁线 · 编译器与运行库", [
        ("只换软件镜像，同一份配方", "1.346 → 1.517 秒，慢 12.7%", "第十节"),
    ]),
    ("第三段 · 半层底座，长文", [
        ("同一配置换成长文", "有效 MFU 10.98% → 17.83%，步时反而慢 4.6%", "第十一节 · 衔接②"),
        ("优化器里每块专家权重搬了设计的 2.5 倍", "修掉快 6.3%（局部修法 −7.3%），不改精度", "第四节 · 站 19"),
        ("定稿后同一颗融合核：去掉耗时估计；把估计校准准", "去掉快 3.8%；校准后全部变慢", "第十一节 · 11.4"),
        ("128 片全量离线编译一格", "1522 → 181 秒（采用的组合），跟半层一样快", "第十一节 · 11.5"),
        ("同一个调度重叠变换，换一种梯度精度再用", "FP32 梯度上快 0.29 秒，BF16 上反而慢 0.68 秒", "第十一节 · 11.6"),
    ]),
    ("准入", [
        ("开着一个转置开关，同一份程序、同一批数据跑 12 次", "11 次逐位相同，1 次第 9 步起分叉", "第十二节"),
        ("只换专家权重的切法", "第 0 步 loss 就差 4.5e-3", "第十二节"),
        ("定稿 300 步对长文起点比 loss", "性能改动只差 −1.7e-6；定稿对起点 −3.5e-5，几乎都来自保留的三处 BF16", "第十二节"),
    ]),
    ("旁线 · 稀疏注意力核（公开 Hy4 的 DSA）", [
        ("每个 query 只挑 2048 个 key，交给现成的块稀疏核", "块一块都跳不掉（激活 100%），算量跟稠密一样", "第六节"),
        ("照 MoE 的分工写一颗稀疏核：小核搬行、主核只做大块乘法", "单层单测 32K 快 1.29／1.61 倍、256K 快 5.9／8.2 倍；接进整模型，256K 快 2.18 倍，32K 还慢（那时的读数）", "第六节"),
        ("冲 3 倍时，把主核每步露出的约 1.06 秒按等待原因拆开", "最大一块四成不像通信，在等最慢的那颗设备；那 profile 一直抓的是哪一颗", "第六节 · 6.5"),
        ("两个省掉换布局的开关，快了约 0.28 秒", "快了，复跑却分叉，先停下；查清根因以后接回", "第六节 · 6.5"),
        ("从上一层提前收专家权重，露出少了 66 毫秒", "主核计算多 175 毫秒，一步反而慢 137–307 毫秒", "第十五节"),
    ]),
]
# 第二个模型（第十六节，延伸阅读）：一夜七刀里查出来的，12-07 起退到折叠里
_FLASH_ROWS = [
    ("主核上两个搬运核，按带宽一次该约 0.2 毫秒，实测 1.4–2.2 毫秒", "修好 −10.8%，一半收益不在这两个核里", "第十六节"),
    ("换一个模型，逐键比 1430 个配置键", "三处值一样、没生效；照搬其中一处的分法，反而慢 2.1%", "第十六节"),
    ("第一次上卡拆账，最大的一块不是 MoE", "那一块 3.62 秒，占一步将近四成；挪掉以后一步 −36%", "第十六节"),
    ("专家之间的激活连空行也照算，缓冲是主线的 3 倍", "只算有效行 −6.8%，主线上同一招没采用", "第十六节"),
    ("一颗单测里跟原来一位不差的核，上卡第 2 步起结果就不一样", "同一份程序复跑，却各自一位不差", "第十六节"),
    ("账上的「等通信」：把路由强行摆匀，再量一次", "步时 −12.0%，少掉的几乎全是等待", "第十六节"),
]
_FOUND_N = sum(len(g[1]) for g in _FOUND_ROWS) + len(_FLASH_ROWS)
assert _FOUND_N == 30, "开场大表行数变了（%d），讲义里的「30 件事」要一起改" % _FOUND_N
# 12-07 改 60 分钟版：台上 7 行，按主线第三到六节的顺序，每行只指主线小节；其余 23 件（含 Hy4 flash 6 件）收进折叠
_TOP_KEYS = ["原样跑，一步 12.743 秒", "注意力反向跳块，少算约 340 毫秒", "一道只改先后的屏障", "优化器里每块专家权重搬了设计的 2.5 倍",
             "只录一颗芯片，读出注意力核「每单位运算慢 2.3 倍」", "滤掉长文档，按块数推该省约 578 毫秒", "每个 query 只挑 2048 个 key，交给现成的块稀疏核"]
_ALL_ROWS = [r for _t, rows in _FOUND_ROWS for r in rows]
assert all(any(r[0] == k for r in _ALL_ROWS) for k in _TOP_KEYS), "台上那几行要在全表里"
_TOP = [
    ("原样跑（短文 12.743 秒），主核 59.3% 在等通信", "改切法一刀 −45.4%：每层每设备要搬的约 77 → 12 GB", "第三节 · 站 1"),
    ("注意力反向跳块，少算约 340 毫秒", "步时只快 78 毫秒", "第四节 · 4.1"),
    ("一道只改先后、不改数值的屏障", "−6.9%，小核的活一点没少", "第四节 · 4.2"),
    ("优化器里每块专家权重，编出来搬的份数超出设计", "修掉 −6.3%，不改精度", "第四节 · 4.3"),
    ("只录一颗芯片，读出注意力核「每单位运算慢 2.3 倍」", "那颗算了 66 个子块，对方只有 8 个", "第五节 · 5.1"),
    ("滤掉长文档，注意力少了一大半，按块数推该省约 578 毫秒", "一步只快 148 毫秒（2.7%）", "第五节 · 5.2"),
    ("每个 query 只挑 2048 个 key，交给现成的块稀疏核", "一块都跳不掉，算量跟稠密一样；手写一颗核以后，256K 整模型同作业快 2.60 倍", "第六节"),
]
assert all(re.match(r"第(三|四|五|六)节", r[2]) for r in _TOP), "台上那几行只指主线第三到六节（12-07）"
_REST_GROUPS = [(t, [r for r in rows if r[0] not in _TOP_KEYS]) for t, rows in _FOUND_ROWS] + [("换一个模型 · Hy4 flash（延伸阅读）", _FLASH_ROWS)]
_REST_N = sum(len(rows) for _t, rows in _REST_GROUPS)
assert len(_TOP) == 7 and _REST_N == 23
FOUND = ('''
<div class="wrap">
<div class="foundbox" id="found">
  <div class="ft">开场：这次调优查清的 %d 件事</div>
  <p class="fsub">台上只看主线上的 7 件，按讲的顺序排：有的一刀快一大截，有的省了活却没快，有的一开始读错了。</p>
  <table class="t9 ftab"><thead><tr><th>现象</th><th>多大</th><th>在哪讲</th></tr></thead><tbody>
''' % (_FOUND_N,)
    + "".join(_frow(*r) for r in _TOP)
    + '''</tbody></table>
  <details class="foldfig"><summary><b>其余 23 件</b>：按编年史排，最后是换模型那一夜的 6 件</summary>
  <p class="fnote">子块：注意力按 1024 × 1024 切成的小块；静态公式：模型自带的分子公式，按整行因果和全部 token 算（第二节）。</p>
  <table class="t9 ftab"><thead><tr><th>现象</th><th>多大</th><th>在哪讲</th></tr></thead><tbody>
'''
    + "".join(_fgrp(t, len(rows)) + "".join(_frow(*r) for r in rows) for t, rows in _REST_GROUPS if rows)
    + '''</tbody></table>
  </details>
  <details class="foldfig"><summary><b>编年史全图</b>：三段、28 站，一站一站往下</summary>
__FIG_CHRON__
  </details>
</div>
</div>
''')

DATA_TABLE = '''
<div class="wrap" id="tab-data">
  <details class="foldfig"><summary><b>页首这几个数的口径与读数对照</b>：有效 MFU 怎么数、三份数据上的起点和终点</summary>
  <p>口径：长图文（按生产图像比例，一行基本一整篇），终点是 30 步短格；20 层同一个作业里首尾比，原始代码慢 «STD_X_T» 倍，4.3% 是推导值（<a href="#s七">第七节</a>）；编译指 128 片一格独占一台编译机：1522 → 181 秒。<b>局限</b>：页首的数只量在长图文上；长短文档混拼、全是短文档两种数据，新版还没测，后者是下一步第一优先（<a href="#s七">第七节</a>）。</p>
  <p><b>本课的 MFU 都是「有效 MFU」</b>：分子只算模型真正需要的矩阵乘（训练按前向 × 3；不算重算、优化器、冗余计算、跨文档注意力和填充 token；补上框架漏算的 MTP 头（多预测一个 token 的附加输出层），视觉塔按实际图像块数），除以步时和每设备峰值 1155 TFLOP/s。它在短文档上只有框架日志口径的一半出头、长文上几乎一样；把重算、优化器、冗余都算进去的「硬件 MFU」定稿那格（站 27，约 4.12 秒那一步）是 36.5%，口径不同（<a href="#s二">第二节</a>）。</p>
  <table class="t9"><thead><tr><th>读数对照（步时 · 有效 MFU）</th><th>20 层起点（原始代码）</th><th>20 层终点（定稿，同一个作业）</th><th>39 层终点（半层底座；站 27 定稿之后又走三步）</th></tr></thead><tbody>
  <tr><td><b>短文</b></td><td>12.743 秒 · 2.30%</td><td>—</td><td>—</td></tr>
  <tr><td><b>长文（以文字为主）</b></td><td>12.914 秒 · «HERO_START_MFU_T»%†</td><td>2.228 秒 · 24.16%</td><td>3.868 秒 · 25.74%</td></tr>
  <tr><td><b>长图文</b></td><td>12.899 秒 · 4.25%†</td><td>2.253 秒 · 24.35%</td><td>3.923 秒 · 25.88%</td></tr>
  </tbody></table>
  <p style="color:var(--gray);font-size:14px">页首用的是长图文那一行（标准口径）。† 推导值：原始代码自己不打有效 MFU，借同一个作业里定稿那格的有效分子。短文那格是编年史站 0（另一个作业、取第 20–35 步、分子不同），只作参考，没做同底座首尾比。39 层终点是 30 步短格（取第 13–20 步）；长图文同配置 200 步长跑 3.912 秒、25.95%，不比 30 步格慢；长文 3.941 秒、25.22%（第十一节）。之后又走几步：半层新代码复跑 3.81 秒、有效 26.6%（长图文，第十六节）；128 片全量上卡 7.35 秒、26.8%（第十一节）。中间各站换过底座和数据，例如第一节的 5.31 秒是半层底座、短文；编年史从短文起跑（12.743 秒），跟页首长图文的 12.899 秒是同一份原始代码、换了数据。</p>
  </details>
</div>
'''

QUIZ = '''
<details class="foldfig" id="qzbox"><summary><b>🎯 开场热身：三道题</b>
  <span class="why">—— 第一问复习专题八，后两问预习这一讲。<u>不做也不影响这一讲</u></span></summary>
<div class="qz9">
<p><b>第一问</b>：专题八判「TPU 跟 GPU 的这个差算不算数」，拿什么比？</p>
<details><summary>看答案</summary>
<p>拿 GPU 自己跟自己的差比：同样设置的 GPU 多跑几份，两两之间最大的那个差叫噪声上限，是一把尺子。
  性能也一样：「快了一点点」算不算数，要先知道同一份程序重跑差多少（第二节给这把尺子）。</p></details>
<p><b>预习</b>（先想一想，这一讲里揭晓）：</p>
<ol start="2">
<li><b>第二问</b>：滤掉长文档，按块数推一步该省约 578 毫秒，实际只快 148 毫秒。剩下的去哪了？（<a href="#s五">第五节</a>）</li>
<li><b>第三问</b>：一道只改先后、不改任何数值的屏障，主核一条运算没少算，小核一条通信没少传，一步却快了 6.9%。为什么？（<a href="#s四">第四节</a>）</li>
</ol>
</div>
</details>
'''

FORMULA = '''
  <div class="fcard" id="card-mfu">
    <div class="ff">MFU ＝ 有用的计算 ÷（步时 × 峰值）</div>
    <table class="t9"><tbody>
    <tr><td>有用的计算</td><td>每个设备每步 «EFF_TF_T» TFLOP</td></tr>
    <tr><td>峰值</td><td>每个设备 1155 TFLOP/s（BF16；一颗 v7x 芯片 2 个设备）</td></tr>
    <tr><td>理想步时</td><td>«EFF_TF_T» ÷ 1155 ＝ <b>«IDEAL_T» 秒</b></td></tr>
    <tr><td>实测步时</td><td><b>«CTL_T» 秒</b>，是理想的 «GAP_T» 倍；MFU ＝ «MFU_T»</td></tr>
    </tbody></table>
  </div>
'''

LANES_TABLE = mini("tab-lanes", "一步里同时有三条车道在跑",
    ["车道", "上面跑什么", "比方"],
    [("主核在算", "矩阵乘、注意力、各种胶水、优化器", "师傅干活"),
     ("小核 0", "交给它的集合通信、token 的排序和搬运；排成一条队，先来先做", "小工甲"),
     ("小核 1", "同上，另一条队", "小工乙")],
    ["v7x 每个主核（TensorCore）配两颗小核（SparseCore）：每颗芯片 2 个主核、4 颗小核，即每个主核配 2 颗（Google Cloud 官方 TPU7x 页面）。",
     "集合通信交给小核跑，主核发出去以后可以接着算别的；什么交给小核、交给哪一颗，由编译器和运行库决定（第十节会看到这个决定会随版本变）。"])

SEC_TIME = sec("s一", "一", "一步的时间去哪了") + '''
  <p class="station">工具 · 解剖样本取自半层底座、短文数据上的一步</p>
  <div class="note"><span class="t">先拿一站当解剖样本</span>一步 «CTL_T» 秒；按真正需要的计算、全按峰值跑只要 «IDEAL_T» 秒。<b>剩下的时间去哪了？</b></div>
''' + QUIZ + '''

  <h3>1.1　MFU 是一个比值</h3>
  <p>分子和峰值都是定的，<b>能动的只有步时</b>：理想步时 ÷ 实测步时就是 MFU。</p>
''' + FORMULA + '''

  <h3>1.2　步时拆三块：在算、在等、空着</h3>
__FIG_BUDGET__
  <p>在算的那部分为什么也慢（算得慢、算了不需要的），第二节起讲；这一讲主要管那四成在等。</p>

  <h3>1.3　师傅和小工：主核、小核，和「藏住」</h3>
  <p>专题五的工坊接着用：<b>主核是师傅</b>；<b>小核是跑腿的小工</b>，每个师傅身边两个，把工具送来（all-gather）、把修改意见交回（reduce-scatter）。</p>
''' + LANES_TABLE + '''
  <p>小工跑腿的时候，师傅手上要是还有别的活，这趟腿就不花时间，叫<b>藏住</b>；师傅手上没活了，只能干等，等的这一段叫<b>露出</b>。只有露出的那一截算进步时。</p>
''' + fold('再对两处：通信流、谁等谁', '''  <p>GPU 上 NCCL 的通信默认是占 SM 的 kernel，TPU 上编译器可以交给小核（本讲配置里多数如此），每颗小核的队相当于一条通信流。主核上谁等谁是编译时排定的：GPU 上用 PyTorch eager 时你在代码里挪 wait，TPU 上只能劝编译器（第四节；延伸阅读第十一节）。</p>''') + '''
  <p>调度器（编译器里排先后的那一步）在主核的指令里给每趟腿排两个点：<b>发起</b>（start），从这里开始跑；<b>完成点</b>，主核走到这里必须等它跑完才能接着走。完成点排在哪是调度器定的，不一定紧挨着真正用结果的地方。</p>
  <p>发起和完成点之间夹着的主核计算，后面叫<b>括号</b>：括号里夹的计算越多，这趟腿越藏得住。</p>
__ANIM_HIDE__
  <details class="foldfig"><summary><b>动画第二幕的静态版</b>：三条通信，哪条藏住、哪条露出</summary>
__FIG_HIDE__
  </details>

  <h3>1.4　一层反向：主核在等谁</h3>
__FIG_LANES__
  <p>看第一段红：就是动画里那条专家梯度 reduce-scatter，完成点排在第 6.1 毫秒，主核在那儿停了 10.1 毫秒，可这个结果要到优化器才用。
    小核 1 这一层只忙了六成。<b>主核等，不是小工忙不过来，是完成点排在了它眼前、那趟腿还没跑完。</b>
    从主核停下来的那一刻往回追，一条接一条的依赖串成一条链；决定步时的，是最长的那条链，叫<b>关键路径</b>。</p>
''' + fold('三条车道怎么记账：主核的时间一分不剩地分进「在算」「在等」「空闲」', '''
  <p>profile 里主核那一行，每个叶子算子有一段自身时间（不含它里面再调用的）。按算子类别分两类：矩阵乘、注意力、各种融合计算记「在算」；停在某条异步通信的完成点上、或者主核自己跑同步集合（跑完才能往下走的集合通信，例如站 7 那串 all-to-all，师傅停下手亲自去对账），记「在等」。两类加起来，跟设备一步差的就是空闲；1.2 那张图的账就是这么记的，空闲不到 2 毫秒。</p>
  <p>小核那两行按事件累加忙时。小核的忙时只说明它多忙，不说明主核在不在等它：主核等不等，要看完成点排在哪（上图第一段红）。</p>
''') + '''
  
''' + quiz("图里这一层（79.6 毫秒）主核算 51.9 毫秒、等 27.7 毫秒，小核 1 忙 49.2 毫秒。如果小核 1 上的活全部快一倍，这一层最多能快多少？",
           "不是简单的「省一半忙时」。主核等的那 27.7 毫秒，要看每一段等的那条通信快一倍以后还露不露出来：第一段那条 reduce-scatter 从 16.2 变 8.1 毫秒，主核第 6.1 毫秒就走到它的完成点，仍要等 2.0 毫秒；"
           "本来就藏住的那些，快了也不省时间。") + '''
  <p class="bridge">从哪下手，先别急：「有用的计算」这个分子是怎么数的？快了一点点又算不算数？下一节先把数量准。</p>
</div></section>
'''

PREPACK_TABLE = mini("tab-prepack", "换一份打包更好的数据：核一行没改，分子先变了",
    ["", "在线打包（原来）", "离线预打包"],
    [("填充", "«PREPACK_PAD_OLD»%", "«PREPACK_PAD_NEW»%"),
     ("有效分子（每设备每步）", "«PREPACK_EFF_BEFORE» TFLOP", "«PREPACK_EFF_AFTER» TFLOP（＋18.9%）"),
     ("步时", "«PREPACK_STEP_OLD» 秒", "«PREPACK_STEP_NEW» 秒（−2.4%）")],
    ["实测（20 层底座，同一分配，第 5–9 步）：在线打包的打包器只开一行、下一个样本放不下就收行，留下 12.6% 的填充（第 0–49 步统计；步时窗口第 5–9 步是 15.1%）；离线按 best-fit 先打好、一行写成一条记录，训练用的数据管线读回来逐 token 一致，整份数据的填充 0.36%（在线打包按整份数据算是 12.42%）。",
     "有效分子随数据变：填充少了、一行里的文档多了，有用的计算就多。同一格的有效 MFU 从 9.07% 变成 11.04%，主要是分子变了，步时只快 2.4%。"])

TRAPS_TABLE = mini("tab-traps", "这次调优里真踩过的五个坑",
    ["坑", "当时读到什么", "怎么躲"],
    [("作业的第一格整体偏慢", "有一次整格慢 «FIRSTCELL_SLOW_PCT»%", "第一格不拿来当比较基准（放一个预热用的对照），读数窗口往后取"),
     ("抓 profile 的那一步", "主机步时多约 «PROFILE_STEP_EXTRA_S» 秒", "窗口避开抓 profile 和写盘那两步"),
     ("数据管线供不上", "一格报 «PIPE_FAKE_S» 秒；前面几步其实约 «PIPE_SLOW_S» 秒，抓 profile 那一停，管线攒够了缓冲才快起来", "先看逐步步时平不平，不平先别读"),
     ("合成数据的图像槽太多", "「加视觉塔」读成慢 «VIT_INFL_BEFORE»%；按真实数据的槽数只慢 «VIT_INFL_AFTER»%", "合成数据的形状要跟真实数据对齐"),
     ("只录了一颗芯片", "读出「注意力核每单位运算慢 2.3 倍」", "按最忙的设备读（第五节、15.5）")],
    ["实测：前四条都出自这次调优的作业日志；第四条是一份合成图文数据每行有 16384 个图像槽（只填了约 0.7%，真实数据填约 77%），视觉塔按槽算、空槽也算；把每行槽数改成跟真实数据同比例（2048）以后重测。",
     "每一条当时都让我们读错过一次方向，所以这里不讲来历，只列读法。",
     "第六个坑：拿编译产物的静态指令数挑核的块形状，预测快 13.9% 的那个，上卡慢 7.7%（给稠密注意力核挑块形状时的上卡读数）；核的代码一变大就别信静态数，上卡（延伸阅读 13.4）。",
     "数据管线那一条的后话：一个约 2 秒一步的 9 层配置（倒序阶梯里用的截层），每台加载主机只开 1 个加载进程时，整步被一台主机拖住（它每步等数据约 636 毫秒）；开到 4 个，步时 2.037 → 1.374 秒、2.044 → 1.133 秒。加载进程数不能超过每台主机分到的数据文件数，超了先报错，其余主机卡在集合通信上，半小时后才报切片故障。"])

SEC_MEASURE = sec("s二", "二", "先把数量准：分子、尺子、测量陷阱") + '''
  <p class="station">工具 · 全程都用；站 10 换数据在 2.2 讲</p>
  <p class="lead">动手优化之前先保证分子和步时是真的，骗法有两种：<b>MFU 虚高</b>（2.1）；<b>把噪声当收益</b>（2.3）。</p>

  <h3>2.1　分子：只数模型真正需要的</h3>
  <p>一行 32K 个 token 是拼起来的好些篇。每个 token 只看同一篇里、自己前面的，画出来是对角线上的小三角；静态公式却按一整个大三角算，填充也当有用功。</p>
__FIG_DOCMASK__
__FIG_NUMERATOR__
  <p>所以同一次运行，两种口径能差将近一倍。</p>
''' + fold('有效分子的公式和五项口径：扣什么、加什么、为什么不计重算', '''
  <p>有效分子 ＝（权重类运算 ＋ 静态公式漏计的 MTP 输出头）× 有效 token 比例 ＋ 注意力 × 文档内配对比例 ＋ 视觉塔按实际图像块。</p>
  <table class="t9"><thead><tr><th>扣什么／加什么</th><th>为什么</th></tr></thead><tbody>
  <tr><td>扣跨文档的注意力</td><td>一行约 28–32 篇文档（在线打包约 28、预打包约 32），注意力只在文档内做因果</td></tr>
  <tr><td>扣填充</td><td>填充 token 不训练，可照样被送进专家、照样算</td></tr>
  <tr><td>加 MTP 输出头</td><td>每个 token 都真算，静态公式漏了</td></tr>
  <tr><td>加视觉塔，按实际图像块</td><td>空槽位、跨图的注意力不算</td></tr>
  <tr><td>不计重算</td><td>重算是实现的选择，不是模型要的量</td></tr>
  </tbody></table>
  <p>单颗核的效率也一样先数对运算量：注意力的融合反向核一次做 5 个矩阵乘（重算 QKᵀ、dP、dV、dK、dQ），少数了就会读成只到峰值的 «DKV_EFF_WRONG»%，数对了是约 «DKV_EFF_RIGHT»%。</p>
  <p>有效分子管不到的，并报两个参考量：注意力按实际执行的块算的「核执行」量；每芯片每秒处理多少 token（不依赖运算量怎么数，跨口径比较用它）。</p>
  <p>注意力换成稀疏以后，分子还要再分：照稠密该算的数（同样的训练量用了多久），还是只数真做了的（硬件用得好不好），同一步能差近十倍（13.1）。</p>
''') + '''
  

  <h3>2.2　换了数据，分子先变</h3>
''' + PREPACK_TABLE + '''
  <p><b>换了数据的两格，比步时</b>；要比有效 MFU，先写明是哪份数据。</p>

  <h3>2.3　尺子：同一份程序重跑，差多少</h3>
__FIG_RULER__
  <p>造法跟专题八一样：同样的设置跑几份，两两之差取最大，叫尺子。同一个作业里是 0.002 秒，一条生效的开关快 0.145 秒，是尺子的 72.5 倍；跨作业比，尺子要放宽到 0.018 秒。所以比收益尽量放进同一个作业。</p>
''' + fold('那几格「白跑」是怎么来的：程序跟对照逐条相同的开关，正好当重复测量', '''
  <p>一组 8 条开关逐条拆，两条生效，1 条改了程序但步时不变，5 条编出来的程序跟对照一模一样，上卡之前就能知道它们是空操作（第十节回来讲「看产物」）；其中两条合成一格，共 4 格跟对照排在同一个作业里上了卡，正好当重复测量。</p>
''') + '''
  

  <h3>2.4　测量本身会骗人</h3>
''' + TRAPS_TABLE + '''
  <div class="note"><span class="t">两道关</span>听到一个 MFU，先问分子怎么数；听到一个提速，先问超没超尺子。</div>
''' + quiz("换了一份打包更好的数据以后，同一个配置的有效 MFU 从 9.07% 变成 11.04%。能说程序快了两成吗？",
           "不能。有效分子跟着数据变了（325.18 → 386.56 TFLOP），步时只从 3.105 秒变成 3.031 秒，快 2.4%。换了数据，只比步时。") + '''
</div></section>
'''

FRONT_P1 = mini("tab-front1", "站 0–3：通信字节",
    ["站", "看到什么", "怎么判断的", "做了什么", "快了多少（对同作业对照）"],
    [("0 → 1", "一步里主核 59.3% 的时间在等通信，大半在等专家权重的收发", "反向一层等 246.1 毫秒，专家矩阵乘只有 63.3；通信进行的那段时间里，主核上一个计算都没有。专家按 FSDP 切，字节本身太多，怎么排都藏不住（字节账见 3.1 的折叠）", "换切法：专家轴复用上下文并行那 8 份，每 16 个设备一组合管 32 个专家，组内仍按 FSDP 收齐本组的专家（专家字节降到原来的约八分之一），另外换来 token 通信，约是专家字节的四分之一", "12.743 → 6.951 秒（−45.4%）"),
     ("2", "步时砍掉一半以后，注意力计算仍要约 1,975 毫秒", "另一个较小的模型已经上线、过了数值准入的那套注意力配置，可以直接搬", "搬过来（存注意力输出、调注意力块大小、免一次重排）＋ 层调度器（编译器里专给通信找搭档计算的一道排程，11.4 细讲）", "6.951 → 4.948 秒（−29.0%，对同作业里站 1 加小核分工那格 6.971 秒）；注意力计算 1,975 → 796 毫秒"),
     ("3", "专家的矩阵乘用的还是旧版核", "没单独诊断：新版核已经在别处验证过", "换新版分组矩阵乘核", "4.948 → 4.601 秒（−7.0%）")],
    ["实测（作者私有编年史总表）：站 0 是生产配方原样（专家按 FSDP 切）；同一批里比过两条路：只换更宽的路、不减字节的联合切快 28.8%，减字节的这一刀快 45.4%。这一刀不是不挪权重：组内权重照样要收，只是降到约八分之一（77 → 9.7 GB），剩下换成约 2.4 GB 的 token 收发。每个设备只有 4096 token，这份 token 账远比省下的约 67 GB 便宜。",
     "站 2 合了两步：小核分工、token 分两块、先算 top-k（这三项一起开 +0.3%，在噪声内，没单独量过；站 5 时三项打包一起去掉）和那套注意力配置 ＋ 层调度器。"])

FRONT_P2 = mini("tab-front2", "站 4–7：排法与优化器",
    ["站", "看到什么", "怎么判断的", "做了什么", "快了多少（对同作业对照）"],
    [("4", "第一次录全一步：主核等通信仍占 44%；专家权重收集从发起到完成之间，0 个矩阵乘", "收集用时正常，只是没有计算陪它", "专家权重收集流水化", "4.601 → 4.260 秒（对同作业对照 4.605 是 −7.5%）；中间夹进 2 个矩阵乘，收集用时几乎不变"),
     ("5、6", "（照已有方案试的，事先没有单独诊断）", "站 5 的两样（收潜变量、精简配置）单独叠都变慢、一起开才快：收益来自哪段通信能藏到哪段计算底下，不是字节，也不是运算量（推断：由不可加推出，合开那格没拆账）", "上下文并行改成收潜变量（同时精简配置）；整条序列的 K 一次矩阵乘", "4.260 → 4.101 → 4.021 秒（−3.7%、−2.0%）"),
     ("7", "步尾优化器段 906 毫秒，露出 651 毫秒（原样时只露 158）", "放大是三组同步 all-to-all，合计 497 毫秒（截图那一步 498）：Muon 正交化前要把动量换成「每个设备拿整块矩阵」（当时连参数也一起搬），原来的写法被编译器拆成沿几个设备轴分三步搬", "换一种切的顺序，只沿 FSDP 那一个轴搬一步", "4.028 → 3.577 秒（−11.2%）；优化器段约 819 → 340 毫秒（906 是站 3 那格；截图按「反向结束到一步结束」量是 1094 → 644）")],
    ["试过预取下一层权重：4.948 → 5.388 秒，+8.9%，没采用。实测：站 4 起的「看到什么」来自站 3 那一格第一次录全的一步 profile。站 7 的对照 4.028 秒是同一个窗口（第 5–9 步）重新取的；Muon 在第十一节还会再出场一次。"])

FRONT_P3 = mini("tab-front3", "站 8–12：小核队列，再回到排法",
    ["站", "看到什么", "怎么判断的", "做了什么", "快了多少（对同作业对照）"],
    [("8", "约 4.0 秒那一格，小核 0 被占 3,424 毫秒，占设备一步的 88%；其中 1,203 毫秒不是通信，是 token 重排这类 kernel", "只压主核不见效：注意力反向跳块，注意力核少算约 340 毫秒，步时只快 78 毫秒（同作业对照 3.574 秒）；把通信提前发的调度变换也没用，队列满了，提前也没空位", "跳块照留，但知道了瓶颈不在主核", "3.577 → 3.496 秒（对同作业对照 3.574，−2.2%）"),
     ("9", "同上", "完美重叠的下限就是小核 0 那条队列：要从小核上拿走实活", "token 排序挪回主核（缓冲 7.75 倍，溢出的那步整步回放）", "3.496 → 3.100 秒（−11.3%）"),
     ("10、11", "数据填充 15.1%（第 5–9 步这几步；第 0–49 步统计是 12.6%，2.2 用的是这个）；主核上的 MoE 胶水按整块缓冲读写", "第二节：换数据先变分子；胶水按有效行就够", "换离线预打包数据；MoE 缓冲只读写有效行", "3.100 → 3.031 → 2.946 秒（−2.4%、−2.9%）"),
     ("12", "两颗小核真在执行的只剩 45%、44%，队列不满了；主核每层还停等 20.5 毫秒，参照只有 10.3", "差距全在反向；单项最大是一个输出投影的权重梯度规约，完成点露出 7.2 毫秒。照搬参照的钉核反而慢 2.1%：另一颗小核还有活", "按自己的诊断改三处：规约只钉一颗小核、路由权重的累加挪回主核、那个输出投影的权重梯度提前；缓冲压到 4 倍", "2.946 → 2.731 秒（−7.3%），有效 MFU 12.25%")],
    ["实测：站 8 的诊断来自约 4.0 秒那一格逐事件记账（只录了小核 0，小核 1 是推断）。站 12 三处单测 −0.5%、−1.0%、−3.7%，合开 −4.6%；挪回主核那项离线估能省约 0.36 秒，实测只省 0.03 秒：省下的小核时间原本大半藏在主核计算后面（推断）。",
     "站 10 换数据，有效 MFU 从这一站起跳一档（分子 325.18 → 386.56 TFLOP），步时可以接着比。"])

SEC_STRUCT = sec("s三", "三", "先动大结构：先定切法，再抠细节") + '''
  <p class="station">编年史 · 站 0–12 · 64 片 v7x，20 层底座</p>
  <p class="lead">20 层底座、短文数据，从生产配方原样跑起：</p>
''' + kcards([("kr", "12.743 s", "原样跑；主核 59.3% 在等通信"), ("kb", "−45.4%", "第一刀：按专家切，每层要搬的 77 → 12 GB"), ("kg", "−29.0%", "第二刀：搬来已验证的整套注意力配置"), ("ky", "2.731 s", "13 站以后（有效 MFU 2.30% → 12.25%）")]) + '''
__FIG_FRONT__
''' + fold('原样跑那一步的 profile 全貌（截图）', '''
__SHOT_OV__
''') + '''
  
  <h3>3.1　先砍字节（站 0–3）</h3>
  <p>原样跑，主核 59.3% 的时间在等通信。专家按 FSDP 切（每个设备只存一片，用前收齐），光把一层反向的专家字节搬完，就要这层专家矩阵乘的约 5 倍时间（本课推导），怎么排都藏不住。</p>
''' + fold("这笔字节账怎么算的", '''  <p>每个设备只存每组专家的一小片。一个 MoE 层 256 个专家的权重合起来约 19.3 GB（256 × 3 块 × 6144 × 2048 × BF16），前向收一次、反向重算再收一次，再加上 FP32 的梯度规约 38.7 GB：每层每个设备约 77.3 GB（按形状推算）。只看反向一层：重收 19.3 ＋ 规约 38.7 ＝ 58 GB，按每设备约 186 GB/s（第九节实测的链路速度，借来估算）折成约 310 毫秒，是这一层反向专家矩阵乘（63 毫秒）的约 5 倍（本课推导：58 ÷ 186 ÷ 0.063）；一步里主核光等专家权重收发就 6,811 毫秒。</p>
  <p>改按专家切：专家轴复用上下文并行那 8 份，也就是 64 片的 128 个设备分成 8 组、每组只管 32 个专家（组内仍按 FSDP 切、用前收齐。权重常驻不收：770B 的 BF16 约 1.54 TB，分 8 组每设备约 1.9e2 GB，放不下 94.74 GiB（本课推导）；组内再按专家切、专家并行开到 16：同批对同一基线只快 19.4%（8 组是 45.4%），token 环要走 15 跳；再大的没试过），token 挑中谁就把 token 送过去。每层每设备要收发的从约 77 GB 降到约 12 GB（专家 9.7 ＋ 换来的 token 通信 2.4，按形状推算）。截图上反向一层实际等的是专家矩阵乘的 3.9 倍：那是排出来的结果；5 倍是不管怎么排、光搬完要多久。</p>''') + '''
__SHOT_S0__
  <p>改成专家并行（8 组、每组 16 个设备管 32 个专家）：每层要搬的只剩原来的约六分之一：<b>一刀 −45.4%</b>。</p>
''' + fold('换切法以后同一层的 profile（截图）', '''
__SHOT_EP8__
''') + '''
  <p>第二刀不是自己发明的：另一个已经上线、过了数值准入的较小模型有一套注意力配置，直接搬过来（−29.0%）；再换新版分组矩阵乘核（−7.0%）。</p>
  <div class="note"><span class="t">先定切法，再抠细节</span>等的比算的多几倍，怎么排都藏不住，先换切法、减字节。两刀（按专家切 −45.4%；搬来已验证的整套注意力配置、连同层调度器 −29.0%），一步从 12.743 秒到 4.948 秒，砍掉约六成（本课推导：4.948 ÷ 12.743 ≈ 0.39）；后面再没有一刀超过两成。</div>
''' + fold("站 0–3 逐站四件事：看到什么、怎么判断、做了什么、快了多少", FRONT_P1) + '''

  <h3>3.2　再理排法和优化器（站 4–7）</h3>
  <p>专家权重收集改成流水（站 4，−7.5%），优化器那串同步 all-to-all 只沿一个轴搬（站 7，−11.2%），到 3.577 秒。</p>
''' + fold("站 4、站 7 怎么看出来的：没东西陪的收集，拆成三步搬的优化器（展开阅读）", '''
  <p><b>站 4</b>：一条收集发起到完成之间没东西陪它；改成流水（分几块收，收一块就先算这一块），对同作业对照快 7.5%。</p>
  <p><b>站 7</b>：步尾优化器段露出 651 毫秒，放大是一串同步 all-to-all（每个设备给其余每个各发一份）：Muon 要拿整块动量矩阵（梯度的滑动平均）做几次矩阵乘（叫正交化），先得换成「每个设备拿整块矩阵」，原来被编译器拆成沿几个设备轴（设备网格的一维）分三步搬；换个切的顺序，只沿 FSDP 那一个轴搬一步，−11.2%。</p>
''' + fold("站 4、站 7 前后的 profile 截图", '''
__SHOT_AGP__
__SHOT_S7__
''') + fold("站 4–7 逐站四件事", FRONT_P2)) + ''''''
PIECE_ST89 = '''
  <h3>4.1　小工忙不过来：token 排序挪回主核</h3>
  <p class="station">20 层底座、短文 · 站 8–9</p>
  <p><b>站 8</b>：注意力的反向跳块，少算约 340 毫秒，步时只快 78 毫秒。关键路径不在主核。</p>
__SHOT_SKIP__
  <p>早一点那格（约 4.0 秒，录了逐事件的账）里，小核 0 那条队列被占了步长的 88%，其中 1,203 毫秒是 token 重排的杂活，并非通信；队列满了，通信提前发也没空位。<b>站 9</b>：把 token 排序挪回主核，−11.3%。</p>
__SHOT_S9__
  <div class="note"><span class="t">小工忙，就给它卸活</span>主核在等小工那条队；这时省主核的计算是白省，要从小工身上拿走实活。</div>
''' + fold("之后几站（站 10–12）与站 8–12 逐站四件事", '''
  <p>之后换预打包数据、MoE 缓冲（给每位专家按平均负载预留几倍空位）只读写有效行（各 −2 到 −3%）；<b>站 12</b> 拿一个公开模型的 profile 对照，重新分配小核的活、把缓冲压到 4 倍，−7.3%，到 2.731 秒。</p>
''' + FRONT_P3) + quiz("站 8：注意力反向跳块，注意力核少算约 340 毫秒，步时只快 78 毫秒。按第一节的说法，你先怀疑什么？",
           "省下的计算不在关键路径上。那时关键路径是小核 0 那条队列（约 4.0 秒那格录的：占步长的 88%），主核算得再快，也只是换个地方等。把 token 排序挪回主核、给小核减负，才快了 11.3%。") + ''''''
SEC_STRUCT += '''

  <h3>3.3　衔接①：换到半层底座</h3>
  <p>换成半层底座：78 层主干留 39 层、视觉塔 40 层留 20 层，再加 MTP 头（顺带多预测一个 token 的输出层）。层数减半、切参数的份数也减半，所以每设备的参数和每层的活都跟 128 片全量一样；20 层底座每设备参数只有一半，优化器偏轻。一步从 2.7 秒回到 «SW1_2» 秒，是层数翻了倍，不是变慢。</p>
''' + fold('为什么换底座前后的数不能直接比', '''  <p>同一份推荐配置量两次：20 层底座 «SW1_0» 秒、有效 MFU «SW1_1»%；半层底座 «SW1_2» 秒、«SW1_3»%。层数从 20 到 39，差不多翻了一倍，又多了视觉塔，步时和分子都跟着变。</p>''') + '''
  <p>从这里起，半层底座只跟半层底座比。</p>
''' + fold('为什么显存不能照搬：激活跟层数走', '''
  <p>从半层底座到 128 片全量（78 层），层数 ×2、切参数的份数也 ×2，所以每个设备的参数、优化器状态、每层要算要收的都一样，参数和每层的活一样；128 片实测 7.35 秒，约是半层 3.865 秒那一版的 1.9 倍（层数翻倍，有效 MFU 持平；128 片专用的配置，多一项视觉塔逐层重算，11.3）。激活不一样：它随「每设备 token × 层数」长，每设备 token 两边相同、层数翻倍，全量要存的激活约是半层的 2 倍（本课推导）。峰值也不在同一段：半层底座的峰值在优化器段，全量的峰值在反向开头的激活上。所以凡是多存激活的配置，都要在全量规模上单独离线编一次（第十一节有一个例子）。</p>
''') + '''
  


  <p class="bridge">有效 MFU 11% 是高还是低？拿公开模型放进同样条件比，放在延伸阅读第八节。下一节回到这一讲最常见的现象：主核在等。</p>
</div></section>
'''

SAMECOND_TABLE = mini("tab-samecond", "公开模型反而慢",
    ["形态", "DeepSeek V3", "本讲的模型", ""],
    [("20 层底座", "«SAME_SH_0» 秒，有效 «SAME_SH_1»%", "«SAME_SH_2» 秒，有效 «SAME_SH_3»%", "本讲的模型快 9.5%"),
     ("半层底座", "«SAME_DP_0» 秒，有效 10.30%", "5.470 秒，有效 «SAME_DP_3»%", "本讲的模型快 6.4%")],
    ["实测：DeepSeek V3 的结构叠满本讲模型的全部条件：同一份代码、同一套开关、序列 32K ＋ 上下文并行 8、每设备 4096 token、同一批真实文档，64 片 v7x。两边的有效分子是同一个计数函数，没有混用口径。",
     "本讲模型半层底座那格 5.470 秒是这一组同条件对照自己的读数，跟衔接①的 5.476 秒是两个作业。",
     "配置逐项比过，只有 3 个非结构差异（一边的矩阵乘分块启发式、softmax 缩放的精度、路由是否屏蔽填充）；数据管线不同：DeepSeek V3 没有视觉塔，走文本打包。"])

FLAGCOPY_TABLE = mini("tab-flagcopy", "同一个开关，在两个模型上方向相反",
    ["改动", "放到 DeepSeek V3 上", "放到本讲的模型上"],
    [("本讲模型调好的整套运行库开关", "慢 «FLAGS_ON_DSV3_PCT»%", "（它本来就在用）"),
     ("关掉 BF16 中间结果传播", "快 «NOBF16P_DSV3_PCT»%", "慢 «NOBF16P_OURS_PCT»%（20 层底座）")],
    ["实测：前一行在参照阶梯起点那一格上测；后一行两边各自同分配对照。",
     "实测：原样跑时主核停在小核上那些手动打包的逐层集合通信包上共 1.12 秒，关掉 BF16 中间结果传播后降到约 0.1 秒，离线峰值 89.56 → 82.67 GiB；机理（推断）：显存余量大了，这些包能提前发；本讲的模型没有这种包，关 BF16 中间结果传播只剩代价。要借的是思路（逐层打包、按车道分工、提前一层发），不是开关。"])

SEC_REF = sec("s八", "八", "拿参照比：差在条件，不在模型") + '''
  <p class="lead">结论：把公开模型放进我们的全部条件，它反而比本讲的模型慢；别人报的 49% 和我们的 11%，差距几乎都在精度、实现、序列长度、优化器这些条件上。</p>
  <details class="foldfig"><summary><b>里面有：参照阶梯、同条件直接比、单芯片按最忙的那颗读（展开阅读）</b></summary>
  <p class="station">衔接①之后 · 半层底座起点 5.476 秒 · 不改配置，先找参照</p>

  <h3>8.1　参照阶梯：把别人的配方搬过来，一次只退一个条件</h3>
  <p>参照选公开的 DeepSeek V3（一份 v7x 配方报 48.85%）：先在自己的 64 片上复现到它报的水平，再每次只改一个条件、往我们这边退。</p>
''' + fold('复现那两步：原样 «UP_RAW_S» 秒 → 关 BF16 中间结果传播 «UP_NOBF16P_S» 秒 → 改一项内存开关 «UP_REPRO_S» 秒', '''
  <p>在我们的环境里原样跑是 «UP_RAW_S» 秒；关掉一个叫 BF16 中间结果传播的编译选项（上游 16K 配方里是关着的，跟下面「FP8 换 BF16」不是一回事）降到 «UP_NOBF16P_S» 秒；再把一项流水线内存开关设成上游 C4 配方的取值，到 «UP_REPRO_S» 秒。原样跑和它报的差这么多，原因还没定位。</p>
''') + '''
  
__FIG_LADDER__
  <p>五步相乘约 3.7 倍，几乎全是条件；「实现」那 ×1.49 里七成是那一格没开的配置。</p>
''' + fold('这张阶梯怎么读：行与行的秒数不接续；49% 对 11% 不能拿来跟 3.7 倍对账', '''
  <p>每一行是在自己那一格上单独量的（第一行在 61 层、序列 8K 的格子上，后四行截到 16 层），所以行与行的秒数不接续，只看倍数；第一行从 «UP_NOBF16P_S» 秒那一格起（还没改那项内存开关）。也别拿 49% 对 11% 去跟 3.7 倍对账：每退一步，分子也跟着变（序列变长、注意力变多），MFU 的比和步时的比不是一回事。</p>
''') + '''
  
''' + fold('打折的依据：561 毫秒里 399 毫秒是没开的配置', '''
  <p>最大的一刀「专用实现换成通用实现」（×1.49）要打个折。逐算子拆开，这一刀多出来的 «X149_TOTAL_MS» 毫秒里，约 «X149_CONFIG_MS» 毫秒（七成）是那一格的通用实现自己没开几项 MoE 优化：矩阵乘的分块、两份权重拼成一个核、路由权重的乘法挪位置、token 重排不按最坏缓冲整块读写、两份梯度在缓冲上相加。这些我们的配置早就开了。剩下约 «X149_REST_MS» 毫秒才是两种实现真正的差（本课推导：561 − 399）。<b>连参照自己的配置也要先对齐</b>，再说谁的实现慢。</p>
''') + '''
  
  <details class="foldfig"><summary><b>那 561 毫秒逐项拆开</b>：哪几项是配置没开、哪几项是真差</summary>
  <table class="t9"><thead><tr><th>项</th><th>毫秒</th><th>我们的配置里</th></tr></thead><tbody>
  <tr><td>矩阵乘分块（默认分块 vs 大分块）与两份权重拼成一个核</td><td>133</td><td>有等价物：启发式分块、权重拼核</td></tr>
  <tr><td>路由权重在整块缓冲上做 FP32 乘法</td><td>120</td><td>有等价物：乘法挪到激活上、挪回主核</td></tr>
  <tr><td>token 重排按 7.75 倍最坏缓冲整块读写</td><td>100</td><td>大半有：主核排序、只读写有效行、4 倍缓冲加整步兜底</td></tr>
  <tr><td>两份梯度在缓冲上相加</td><td>46</td><td>拼核以后这一步几乎没了</td></tr>
  <tr><td>激活函数没有只算有效行的专用核</td><td>53</td><td>没有（真差；后来试过，短文 −1.3%、长文持平，未采用）</td></tr>
  <tr><td>专家权重转置拷贝</td><td>75</td><td>试过没成（真差）</td></tr>
  <tr><td>注意力投影的融合核与块配置</td><td>78</td><td>没搬：要求序列不切，跟上下文并行冲突（真差）</td></tr>
  <tr><td>零碎（广播、切片、排序）</td><td>28</td><td>—</td></tr>
  <tr><td>等待异步通信、同步集合</td><td>−26、−34</td><td>这两项我们反而少（参照那边有手动打包的通信要等）</td></tr>
  </tbody></table>
  <p>各项相加 573，对上实测的 561（差 12，误差内）。配置四项之外的部分按实测总差算约 «X149_REST_MS» 毫秒（本课推导：561 − 399；按表里逐项加是 174）。前四项的毫秒是在 DeepSeek V3 那一格上量的，搬到本讲模型上各自还剩多少没逐项量（推断：大半已经拿回）。</p>
  </details>

  <h3>8.2　同样条件下直接比</h3>
''' + SAMECOND_TABLE + '''
__FIG_SELFSLOW__'''
PIECE_BUSIEST = '''
  <h3>5.1　一颗芯片分到一整篇长文档，大家都等它</h3>
  <p class="station">半层底座、短文 · 衔接①之后</p>
  <p>刚换到半层底座时，拿一颗芯片的 profile 跟公开模型比，读出我们的注意力核「每单位运算慢 2.3 倍」。先数这颗芯片这一步算了多少块：</p>
__FIG_BUSIEST__
  <p>注意力的活随数据在设备之间分得不匀；所有设备每层要对一次账，<b>大家等的是最慢的那一个</b>。所以拿到一颗芯片的 profile，先数活，再问它是不是最忙的那颗。</p>
''' + fold('坦白：「慢 2.3 倍」是怎么读错的：分母选错了一颗芯片', '''
  <p>两份 profile 都只录了进程 0 的设备 0（这一格 13 步里有 11 步，最忙的那颗都是 66 个子块）。我们拿这颗芯片注意力的耗时，去除全步平均的有用运算量，得到「每单位运算慢 2.3 倍」。可这颗芯片那一步正好分到一整篇 32K 文档，算 66 个子块；对方那颗只有 8 个。分母应该用这颗芯片自己执行的运算量：每个子块前向本讲模型 68.7 GFLOP、对方 85.9（两边头数、头维不同），按各自执行的块折算是 487 对 290 万亿次/秒。改过来以后，结论反过来，单芯片单测也证实了。</p>
''') + '''
  

''' + quiz("只录了一颗芯片：我们的注意力前向 9.31 毫秒，对方 2.37 毫秒。能说我们的核慢四倍吗？",
           "不能。先数这颗芯片这一步算了多少块：我们 66 个，对方 8 个；按块折算我们反而快（约 1.7 倍）。再看关键路径上最忙的是谁：对方那一步最忙的设备算了 46 个块，没被录到。") + ''''''
SEC_REF += fold("备查：同一个开关，两个模型方向相反", FLAGCOPY_TABLE) + '''
  </details>
</div></section>
'''

TRAIL4 = trail("回看：这一节的调查线（每一步只看一个数）", [
    ("① 现象（5.2）", "−148 ms", "滤掉长文档，一步只快 2.7%"),
    ("② 预期（5.2）", "−578 ms", "按省下的块数推，本该省这么多"),
    ("③ 一重一轻（5.3）", "＋541 ms", "注意力少了，等专家权重通信的时间多了"),
    ("④ 等的是谁（5.4）", "一条链", "每层专家权重的收集和梯度规约，在小核上"),
    ("⑤ 为什么（5.4）", "≈ 130 ms", "注意力本来就压在链底下，只有超出的那截兑现"),
    ("⑥ 换个角度", "最忙那颗", "大家都等它；它的活少了，省下的也只兑现超出链的一截"),
])

CAP_TABLE = mini("tab-cap", "",
    ["", "原数据", "滤掉超过 8K 的文档"],
    [("最忙设备的子块数（每步）", "平均 «BUSY_BLOCKS_PK»", "«BUSY_BLOCKS_CAP»"),
     ("按块数推，本该省", "—", "约 «CAP_UPPER_MS» 毫秒（推断）"),
     ("实测步时（同一分配）", "«CAP_PK_S» 秒", "«CAP_CAP_S» 秒（−«CAP_SAVED_MS» 毫秒）")],
    ["排除「滤完以后 MoE 变得更不均、别处变慢」：MoE 所需缓冲倍数最大值从 «BUF_PK» 变成 «BUF_CAP»，更均衡，没变差。",
     "实测：同一个作业里两格，第 12–19 步；两份数据都是真实图文、离线预打包，第二份把超过 8192 token 的文档（全是纯文本）滤掉，再行内重排。另一件事不要混：在预打包数据上单独测行内重排只快约 1.7%，没进推荐配置。子块数由同一批数据在 CPU 上重放、按注意力核的剪块规则数出来，和日志里的配对占比逐位一致。",
     "推断：「本该省」按最忙设备每个子块的实测耗时（前向 ＋ 反向）乘层数估算，是上限。"])

SEC_BUSY = sec("s五", "五", "最忙的那个设备") + '''
  <p class="lead">长文档让一个设备多算，所有设备都得等它；负载不均还会伪装。</p>
''' + kcards([("kr", "66 对 8", "一颗芯片分到一整篇：子块数差八倍"), ("ky", "578 → 148 ms", "滤掉长文档：该省的 对 实际省的"), ("kb", "？", "剩下的四百多毫秒去哪了（5.4）")]) + '''
''' + PIECE_BUSIEST + '''
  <p class="bridge">那把长文档滤掉，最忙那颗的活少了，步时能快多少？</p>
  <details class="foldfig"><summary><b>这一段出现的几个「对照」各是哪一格</b>：5.476、5.448、5.311、5.300</summary>
  <p>5.476 秒：衔接①，同一份推荐配置放到半层底座的第一次读数。5.448 → 5.300 秒：站 13 自己那个作业里，滤长文档前后的对照和改后（本节自己的同作业对照）。5.311 秒：另一个作业重跑滤完以后那份配置，第一节的解剖样本、第四节屏障的对照都用它（跟 5.300 差在跨作业尺子以内）。比收益时一律用同一个作业里的那一对。</p>
  <p>站 13–16 的读数出自作者私有编年史总表；中间穿插的单项读数（例如 4.2 屏障单独 −6.9%、9.4 限 2 条在飞＋分两颗小核 −3.1%）是旁证，不是站。</p>
  </details>

  <p class="station">站 13 · 数据滤掉长文档（再行内重排） · 5.448 → 5.300 秒（同作业 −2.7%）</p>
  <h3>5.2　现象：注意力的活少了一大半，一步只快 2.7%</h3>
''' + CAP_TABLE + '''
  <p>从这里往后，所有改动都在这份滤掉长文档的数据上比；另一个作业重跑这份配置是 5.311 秒，第一节拆开看的就是它。</p>

  <h3>5.3　拿一重一轻两颗芯片比</h3>
  <p>同一个配置挑两颗芯片：一颗这一步注意力最重，一颗很轻，当滤完以后的替身（推断）。</p>
__FIG_HEAVYLIGHT__
  <p>轻的那颗注意力少了约 672 毫秒，可它在等专家权重通信上多花了 541 毫秒。小核上的活两颗一样多。</p>
''' + fold('这 541 毫秒里有多少是在等更重的设备', '''  <p>分不开；直接证据见 9.3：滤完后这条规约等待 153 → 500 毫秒。</p>''') + '''

  <p class="lead">先做一道小账（分钟数是编的）：师傅一轮的活 10 分钟，小工同时跑腿 7 分钟；师傅提速到 6 分钟，一轮是几分钟？</p>
  <h3>5.4　关键路径：注意力本来就压在一条链底下</h3>
  <p>两件事同时干，一轮花的是长的那件，不是两件加起来：</p>
__FIG_MAXSUM__
__ANIM_COVER__
  <details class="foldfig"><summary><b>动画的静态版</b>：重、轻两颗芯片各一层，橙条长度一样</summary>
__FIG_COVER__
  <p>最重的那颗也等了 518 毫秒：这条链本来就有一截露在外面；多出来的 541，大半是原来被注意力盖住、现在露出来的那截（推断）。</p>
  </details>
  <p>每一层小核都要收专家权重、规约专家梯度。重的芯片，注意力比这条链长，链大半被盖住；注意力一变短，主核算完就得等链。省下的注意力只有超出这条链的那一截能兑现：672 − 541，约 130 毫秒，跟实测的 148 同一量级（账面拆分，不是预测）。</p>
  <p><b>这条链就是现在的关键路径。</b>不先把它变短，砍哪段计算，主核都只是换个地方等。</p>
  <div class="note"><span class="t">不在关键路径上的，省了也白省</span>省下的计算，只兑现超出那条通信的一截。</div>
''' + fold('省了计算却变成等待，这次调优里还在哪两处见过', '''
  <p>同一个项目里另一个较小的模型：按样本跳过注意力块，注意力省了 «SIDE_SMALL_0» 毫秒，一步只省 «SIDE_SMALL_1» 毫秒，多出来的几乎全是露出的通信。本讲的模型更早一档（小核的队列塞满的时候）：注意力反向跳块，注意力核少算约 «SIDE_EARLY_0» 毫秒，步时只快 «SIDE_EARLY_1» 毫秒。三次的共同点：被砍的那段计算，原来盖着一条不随它变短的通信。</p>
''') + '''
  
''' + fold('关键路径一路搬家：这次调优前半段，瓶颈依次落在哪', '''
  <p>从基线到现在，关键路径的落点跟第三节站表的顺序一样：先是通信的字节量（站 1，−45.4%）；再是通信排在哪（站 4–7）；然后是小核的队列（站 9，−11.3%）；现在又回到排法：这根橙条排在哪、能不能跟计算重叠（第四节；延伸阅读第九节）。每砍掉一个，下一个就露出来。</p>
  <p>本课推导：字节按每层专家权重两次收集加 FP32 梯度规约的形状估算。</p>
''') + '''
  
''' + quiz("滤掉长文档以后，如果再把注意力的活砍掉一半，步时会快多少？",
           "几乎不快。现在主核在等专家权重那条链，注意力已经比它短了；再砍注意力，主核只是多等一会儿。要先把那条链变短或者藏起来（第九节）。") + '''
''' + TRAIL4 + '''
  <p class="bridge">主线 Hy4 后面还有一段：换成长文数据，同一套刀重新排名，一路到页首的 3.9 秒（延伸阅读第十一节）。下一节换一个配置、提一个新要求：长序列 ＋ 稀疏注意力，自己写一颗核。</p>
</div></section>
'''

ADMIT_TABLE = mini("tab-admit", "这一刀改了精度：先过专题八那一关",
    ["改动的性质", "例子", "上线前要过什么"],
    [("只改求和顺序、融合、分块、调度、通信方式", "两个开关、分核", "同一份程序复跑逐位（两次每个数的二进制位都一样；第十二节）＋两道轻检查：离线扫一遍被省掉的舍入（代码里写了要舍成 BF16、编译器融合时省掉的那些）；短跑结果在噪声尺子以内"),
     ("改了精度或算法", "梯度从 FP32 改 BF16", "回到对齐流程（专题八），单独标出、单独批")],
    ["这次调优的规矩：性能优化只要不改算法，末位不一样是必然的，不要求逐位，也不重新对齐 GPU；改了精度的不算单纯的性能项。",
     "两道轻检查具体怎么做、先要排除什么（同一份程序自己跑两次就不一样、两边初始权重不同），第十二节讲。"])

SEC_LINK = sec("s九", "九", "真卡在链路上的那一条：链路、排队，和一加一大于二") + '''
  <p class="station">站 14 · 梯度 BF16 ＋ 两条运行库开关 · 5.311 → 4.413 秒（−16.9%；对照是滤后基线 5.311 秒）</p>

  <h3>9.1　链最可能卡在芯片之间的链路上</h3>
  <p>小核不够用？把同一类通信按字节和耗时画出来：</p>
__FIG_LINKBW__
  <p>收集和规约、FP32 和 BF16、一颗小核和两颗小核，全落在同一条线上：每设备约 186 GB/s。<b>这条链不卡在小核个数上（实测），最可能卡在芯片之间的链路带宽上</b>（推断）。在现在的设备网格映射下，它缩不动，只能少搬字节。</p>

  <h3>9.2　砍一刀：梯度改 BF16，再加两个开关</h3>
  <p>专家梯度原来按 FP32 规约。改成 BF16，字节减半；再加上公开配方里的一组 8 条运行库开关，真生效的是两条（开关甲、开关乙，都是让编译器排通信更自由）。</p>
__FIG_PERLAYER__
  <p>反向每层从 79.7 毫秒缩到 58.4 毫秒，主核的计算几乎没变（50.2 → 49.9），少的全是等（每层 29.5 → 8.5 毫秒）。</p>
''' + fold('「梯度 BF16」实际改了哪几处', '''  <p>实际是 12 处精度写法一起切成 BF16，梯度整体 BF16 是其中一处；站 25–27 又把其中 9 处改回参考写法，留下梯度整体、专家权重梯度、路由梯度三处。只切梯度整体那一处，在长文起点上是 −4.6%（跨作业）；定稿之后第一版配置上（路由先挑 top-k 那一版）把它改回只慢 0.8%，页首之后那一版上单改这一处是 +13.6%，几格配置不同，原因没拆。</p>''') + fold('坦白：我们一度把这一刀解释成「两颗小核一起跑」', '''
  <p>改完以后，专家梯度规约从固定在小核 1 上，变成编译器分给两颗小核同时跑，每层墙钟也正好减半。于是我们先写成了「两颗小核并行，所以快一倍」。后来把五种组合放在一张图上（9.1），单核双核的速度一模一样：减半全是因为字节减半。解释听着越顺，越要换一个配置量一下。</p>
''') + '''
  
''' + ADMIT_TABLE + '''

  <h3>9.3　一加一大于二？</h3>
  <p>在原数据上单测，梯度 BF16 快 6.5%，那组 8 条开关合起来快 5.7%（在原数据上只合起来量过），相加约 12%；合开却快了 16.9%（超可加）。</p>
  <div class="note"><span class="t">先想一想</span>这三个数，各是在哪份数据上量的？</div>
__FIG_ADDITIVE__
  <p><b>两个单项量在原数据上，合开量在滤掉长文档的数据上。</b>原数据上注意力很长，把这条链大半盖住了（第五节），砍链的改动在那里量出来必然偏小。</p>
'''+'''
  <p>在新数据上重测梯度 BF16：单项就有 12.4%。</p>
''' + fold('按相乘推，一步该是多少', '''  <p>两刀打在同一条链上，没有协同时拿相乘当零假设，不拿相加：第一刀砍掉一截，第二刀只能在剩下的那截上再砍一个比例。拿同一份数据的单项相乘推，一步该到 4.341 秒；实测 4.413 秒，比推的还慢一点，没有超可加。</p>''') + '''
  
  <p>「一加一大于二」<b>多半是口径</b>：先查两个单项和合开，是不是同一份数据、同一批机器、同一个窗口量的。</p>

  <h3>9.4　少搬不了的，就藏</h3>
  <p>在现在的切法下，再少搬字节就都要改精度了。站 14 之后这条链每步还露出 0.38 秒，小核上一共才跑 1.39 秒，原理上藏得住；一部分是跟 token 收发挤一条队晚到了。</p>
''' + fold('砍完还露出的 0.38 秒是怎么回事', '''  <p>这条链一步在小核上跑约 1.39 秒，比主核一整步的计算短得多，原理上能全藏住；可砍完站 14 那一刀，它还露出 0.38 秒。这 0.38 秒没再拆账，盖不住和排队两种原因都有；这一节只处理排队：它跟 token 的收发挤在同一颗小核的一条队里，排在后面就晚到了。</p>''') + '''
__ANIM_QUEUE__
  <details class="foldfig"><summary><b>动画的静态版</b>：两类通信挤一条队 vs 各排一队</summary>
__FIG_TWOQUEUE__
  </details>
  <p>同时在飞（已发出、还没完成）的异步收集限 2 条，再把两类通信分给两颗小核各排一队，合起来在站 14 上快 3.1%。</p>
''' + fold('编年史记的是哪个数', '''  <p>这两项叠到下一节的站 15 上跨作业量是 −2.4%，编年史按后者记（站 16）。</p>''') + '''
''' + fold('还有哪些办法、为什么没做：少搬字节的两条路，和存下来不用再收', '''
  <ul>
  <li>专家权重收集改成 FP8、专家梯度规约做量化通信：都能让链再短一截（推断：各省 0.05–0.25 秒），都改精度，要单独批。</li>
  <li>前向收进来的专家权重留到反向再用，省掉反向那次重收：每层每设备两 GiB 出头（8 层实测折算约 2.13），半层底座 38 个 MoE 层合计约 81 GiB，接近整块显存，放不下（推断）。</li>
  </ul>
''') + '''
  
''' + quiz("把这条链交给两颗小核一起跑，能快一倍吗？",
           "不能。单核双核每设备都是约 186 GB/s，不卡在小核个数上（最可能卡在芯片之间的链路，推断）；实测两颗小核一起收反而慢 1.2%。要么少搬字节（改精度），要么别让它跟别的通信排在一条队列里（限 2 条在飞＋分两颗小核，合起来快 3.1%）。") + '''
</div></section>
'''

TRAIL6 = trail("回看：这一节的主案子（每一步只看一个数）", [
    ("① 现象（4.2）", "−6.9%", "加一道只改先后的屏障，一步从 5.311 到 4.946 秒"),
    ("② 快在哪段（4.2）", "−351 ms", "反向循环 2950 → 2599 毫秒；小核的活一点没少"),
    ("③ 怎么快的（4.2）", "801 → 1261", "通信括号里夹的计算多了，主核等得少了"),
    ("④ 为什么（4.2）", "7.1 GiB", "一块被提前收进来的数据，从前向之前活到优化器段"),
    ("⑤ 反过来（4.4）", "＋107 ms", "一颗核快了，完成点被挪到没东西盖住的地方"),
])

SMALL_SCHED = mini("tab-sched-small", "同一条规矩的另外三个例子",
    ["改动", "省了什么", "一步变化", "为什么"],
    [("iHC 里 MoE 分支的输出存下来、反向不再重算", "主核计算约 «WO_COMPUTE_MS» 毫秒，token 规约的等待约 «WO_WAIT_MS» 毫秒", "«WO_CTL» → «WO_S» 秒（−3.6%）", "兑现的是 token 规约那段等待；专家权重那条链没短（＋«CHAIN_DELTA_MS» 毫秒），所以只拿到一部分。代价：每层多存一份，峰值显存 ＋«WO_MEM_GIB» GiB；64 片跑全部 78 层放不下（«WO_FULL_GIB» ＞ «MEM_LIMIT_GIB» GiB），半层底座放得下，站 15 起一直带着"),
     ("把每步约 «A2A_TC_MS» 毫秒的 all-to-all 从主核交给小核（新版本上这批 all-to-all 默认留在主核上同步跑，第十节讲）", "主核上那 «A2A_TC_MS» 毫秒同步通信", "只少 64 毫秒（−1.3%，叠在屏障之上量的；不加屏障放不下）", "主核还得等小核做完（«A2A_WAIT_MS» 毫秒）；小核跑它要 «A2A_SC_MS» 毫秒，不比主核快；不再同步跑 347.6、仍要等小核 187，净该少约 160 毫秒，实测只少 64：差的约 100 推断是这批通信跟专家权重收集、同步 all-reduce 抢链路；挪地方不等于省"),
     ("限制同时在飞的通信条数", "—", "«ICI1_BASE» → «ICI1_S» 秒（＋3.6%）", "反向循环里括号夹的计算 1261 → 620：括号被压短，通信又露出来")],
    ["实测：三行各自同一个作业里的对照；MoE 分支输出那一行叠在第九节最好那一格上又快 3.7%（«WO_STACK_0» → «WO_STACK_1» 秒）。",
     "all-to-all 那一行要先加屏障才放得下：不加屏障时强交给小核，编译器把这批通信提前进反向（推断：调度之前那一步），峰值多 8.1 GiB；加了屏障它们留在优化器段。"])

SEC7_HEAD = sec("s四", "四", "主核在等，多半是调度排错了") + '''
  <p class="lead">小核 1 只忙六成，主核照样在等（第一节）。下面三个例子都在主线 Hy4 上，各走一条路。</p>
__FIG_WAITFORK__'''
PIECE_BARRIER = '''
  <h3>4.2　小工闲着：一道屏障，快 6.9%</h3>
  <p class="station">半层底座、短文 · 站 15</p>
  <p>在优化器之前加一道屏障，告诉编译器：优化器那段的通信，别往前挪。不改任何数值。一步从 5.311 秒（第一节解剖的那一步）到 4.946 秒（单独量、跨作业；差 0.365 秒，是跨作业尺子 0.018 秒的二十倍，本课推导）。</p>
__FIG_PHASES__
  <p>快的几乎全在反向循环：2950 → 2599 毫秒，每层 79.7 → 70.3 毫秒。可反向循环里小核的活一点没少，主核的计算也没少。少的是等。</p>
''' + fold('完成点为什么排得那么早', '''  <p>第一节那条第 6.1 毫秒就让主核停下的专家梯度规约也是这一类：结果到优化器才用，完成点却排得很早。完成点排在哪，是调度器在显存和重叠之间权衡出来的（推断），下面就是一个看得见的例子。</p>''') + '''
  <details class="foldfig"><summary><b>动画的静态版</b>：那块数据活多久、反向循环里的四个量</summary>
__FIG_BARRIER__
  <p>反向循环里小核 1 忙 1935.7 对 1936.0 毫秒。</p>
  </details>
__ANIM_BARRIER__
''' + fold('加屏障前后同一层的 profile（截图）', '''
__SHOT_BAR__
''') + '''
  <p>没有屏障时，优化器要用的一次参数收集被提前到前向之前，收进来的 7.1 GiB 一路占到优化器段；加了屏障，它挪回优化器段，反向循环里各条通信括号里夹的计算合计从 801 个变成 1261 个。调度器在紧的显存余量下不敢把通信拉长（推断）。</p>
''' + fold('为什么加屏障就快了', '''  <p>那次收集不依赖任何梯度，编译器在调度之前就把它提前了（推断），整个反向都占着这块显存。加了屏障，跨过反向一直占着的数据少了约 6 GiB（峰值少约 3 GiB）。括号拉得越长，通信的输出就要在显存里占得越久；显存紧，调度器就不敢拉长括号，主核就停在完成点上（推断）。做过 FSDP 的会认得：limit_all_gathers 只让当前和下一个单元的权重同时在显存里，怕的也是提前收的东西占地方；这里是编译器自己权衡，这一次权衡错了。</p>''') + '''
  
  <div class="note"><span class="t">提前做之前问三件事</span>用不用得上？要用时到没到？占不占地方？这一次多半坏在第三条（推断）。</div>'''
PIECE_FUSED = '''
  <details class="foldfig"><summary><b>反过来的例子：一颗核快了，步时反而慢；同一条规矩的另外三个例子（展开阅读）</b></summary>
  <h3>4.4　一颗核快了，步时反而慢</h3>
  <p>反过来的例子：把 iHC（4 路残差流在层间的混合，本讲模型特有的结构）那几步融成一颗手写核，这一摊计算每步省约 183 毫秒，一步却从 5.313 秒变成 5.420 秒，慢了约 107 毫秒。</p>
__FIG_FUSED__
  <p><b>核快不快之前，先看它周围的通信排到哪去了。</b></p>
''' + fold('开核以后，调度器把通信排到哪去了', '''  <p>核对调度器来说是不透明的一整块，只能按估的耗时去排。开核以后，调度器把一条专家梯度规约的完成点，从注意力反向之后提到了它之前；原来盖着这条通信的那个大核被挪走了，每层等 10.1 → 16.0 毫秒，各层合计多露约 217 毫秒；前向一条收集、一次同步再多等约 55 和 28 毫秒，合起来约 300，比核省下的 183 多出一百来毫秒。同一颗核在 20 层底座上是误差内。</p>''') + '''

''' + fold('同一条规矩的另外三个例子（存下输出、交给小核、限在飞条数）', SMALL_SCHED) + '''
  <p class="station">站 16 · 9.4 那两项（限 2 条在飞、分两颗小核）叠上来 · 4.147 → 4.049 秒（跨作业 −2.4%）· 短文段到头，有效 MFU 14.37%</p>
  ''' + TRAIL6 + '''
  </details>
''' + quiz("加一道屏障，主核一条运算都没少算，小核一条通信都没少传，为什么快了 6.9%？",
           "因为排法变了。没有屏障时一块 7.1 GiB 的数据被提前收进来、占着显存活过整个反向，反向循环只能排得很紧，通信括号里塞不进计算，主核停着等（这一步是推断）；加了屏障，这块数据挪回优化器段，反向的通信能叠在计算底下，主核等得少了。") + '''
  <p class="bridge">三个例子都在问同一件事：主核在等谁？有时候它等的是另一颗设备。</p>
</div></section>
'''

INTERP_TABLE = mini("tab-interp", "复现一份参照配方：第一次慢了 25%，代码一行没错",
    ["", "第一次复现", "修好以后"],
    [("步时", "«INTERP_S» 秒", "«REF_S» 秒（对上原报告）"),
     ("那颗自定义核在编译产物里", "一个 «INTERP_ITERS» 趟的循环（解释模式）", "一个真正的核")],
    ["实测：那份代码按「当前的后端是不是 TPU」决定这颗核走不走解释模式。离线编译在 CPU 机器上跑，后端是 CPU，于是编出来的是解释循环；原作者在卡上现编，所以没事。改成按目标设备判断，一行。",
     "实测：本讲模型自己的离线产物逐个核过：注意力、专家矩阵乘、排序这些核在编译产物里都真正编成了 kernel，没有退化成循环。"])

A2A_TABLE = mini("tab-a2a", "默认行为变了：同一份程序里的 97 条 all-to-all",
    ["", "放在哪", "代价"],
    [("旧版本运行库（0.0.49）", "全部交给小核", "—"),
     ("新版本（编译器默认）", "全部在主核上同步跑", "每步约 «A2A_MS» 毫秒"),
     ("新版本，强行交给小核", "全部交给小核", "峰值显存多 «A2A_FORCE_GIB» GiB：编译器把这批通信提前到了反向里（推断：调度之前那一步），放不下"),
     ("新版本，强行交给小核 ＋ 优化器前一道屏障", "全部交给小核", "峰值反而少约 «A2A_BAR_SAVED_GIB» GiB；步时只多兑现 64 毫秒（第四节）")],
    ["实测（离线编译产物逐条数）：大头是优化器给专家权重换排布的那几块。版本一换，默认放的位置就变了，配置里一个字没改。"])

LOOK_TABLE = mini("tab-look", "这次调优里三次靠它省了事",
    ["看什么", "看到了什么", "省了什么"],
    [("程序指纹：加了开关以后编出来的程序跟对照比", "一组开关里 5 条编出来跟对照逐条相同", "上卡前就知道是空操作（第二节的尺子正是它们）"),
     ("kernel 在编译产物里是真 kernel 还是循环", "参照代码的一颗核被编成了解释循环", "没把 25% 的差算到别的头上（本节末）"),
     ("两个名字不同的开关，产物比一比", "优化后的程序逐条相同；显存都是 «TWIN_GIB» GiB，上卡都是 «TWIN_S» 秒", "知道是同一个机制，不用重复试两遍")],
    ["实测：前三行出自本讲模型和参照配方的复现；两个名字不同的开关，优化后的程序只差核体里内嵌的源码位置串；反例，离线看通信窗口变没变：另一个模型上，窗口变好了上卡 «WIN_BETTER_PCT»%（噪声内）；窗口没变，上卡反而快 5.5%。窗口既不充分也不必要：变了要上卡核实，没变也不能否掉小核分配这类改动。这条反例出自另一个较小的模型的调优日志：一条通信流水开关离线让专家收集与矩阵乘重叠，上卡 +0.8%，在噪声附近；专家梯度规约改走两颗小核，离线窗口结构不变（夹的指令数、kernel 数都一样），上卡 −5.5%。"])

SEC_COMPILER = sec("s十", "十", "编译器和运行库会变") + '''
  <p class="lead">结论：同一份代码，换个版本编出来的程序就可能不一样（只换软件镜像慢 12.7%，默认行为也会变），所以开关叫什么、核快不快，都以编出来的程序和 profile 为准。</p>
  <details class="foldfig"><summary><b>里面有：换镜像的对照、默认行为怎么变、产物怎么当上卡前的筛子（展开阅读）</b></summary>
  <p class="station">旁线 · 不是一站：一路上换版本、复现参照时撞到的</p>
  <p>前面每一刀都默认一件事：同一份代码，编出来的程序是固定的。其实未必。</p>

  <h3>10.1　同一份配方，只换软件镜像，慢 12.7%</h3>
  <p>复现一份参照配方（不是本讲的模型）时，配方、代码、开关一个不动：一步从 1.346 秒变成 1.517 秒，慢 12.7%。多出的约 170 毫秒里，约 110 是主核在等小核上一个 kernel：它每次慢到原来的三倍多。单独拿出来新旧各离线编一次：</p>
__FIG_BISECT__
  <p>0.0.46 对 0.0.53.1：这个热循环每跑一趟，从 39 个指令包变成 202 个，长了约五倍；代码里展开 8 次，在新版本上编回了旧水平。</p>
''' + fold('新版本到底改了哪种排法', '''  <p>新版本不再对这个热循环（核里反复跑的那个循环）做软件流水（前一件还没做完、后一件已经开工的那种排法），循环里不变的量也不再提到循环外（从指令排布判断）。手动展开 8 次以后，每个元素的计算不变，编译器手里一次有八件活，可以交错着排。不退回旧版本，是因为新框架要新运行库。</p>''') + '''
  

  <h3>10.2　默认行为也会变</h3>
__FIG_A2A__
''' + fold("四种放法的读数表", A2A_TABLE) + '''
  <p>没人改配置，换了个版本，每步多出三百多毫秒的同步通信；强行挪回去又放不下，最后靠第四节那道屏障一起兜住。</p>

  <h3>10.3　看产物，不看名字</h3>
  <p>TPU 上一整步先编成一份最终程序（优化后的 HLO），上卡之前就能整份导出、跟另一份逐条比；GPU 上 PyTorch eager 没有这样一份整步程序，退一步可比两份 profile 的 kernel 名单；torch.compile 能导出生成的代码。这是最便宜的筛子。</p>
''' + LOOK_TABLE + '''
  <p class="deept"><b>边界一：全局开关的收益，常常不在你以为的那颗核上</b></p>
  <p>把片上暂存（主核旁边那块小而快的存储）的上限放大，本意是让注意力核用更大的块；按离线指令数估，注意力核本身只省约 0.25%。实测整步快 2.3%，可快的不在注意力核：</p>
__FIG_VMEM__
  
  <p><b>边界二：离线数指令只能预测不改数据搬运的改动</b>（块改大：预测快 3.5%，上卡慢 6.3%）。产物是上卡之前的筛子，不是判决。</p>
''' + fold('为什么块改大，预测快、上卡反而慢', '''  <p>反例：拿编出来的指令包数估注意力反向核，把块改大，预测这颗核快 3.5%、3.7%；上卡整步慢 6.3%、18.5%，方向都反了。</p>
  <p>块大了，很多行只剩一步，读进 K/V、写回梯度没有计算可以盖住，换行时的搬运露了出来，静态指令数看不到它（推断）。反过来，另一次只改计算、不改搬运的核改动，预测前向快 12.4%，单芯片真机快 10%，对得上。</p>''') + '''
  
  <p><b>开关叫什么、「这颗核更快」，都以产物和 profile 为准。</b></p>
''' + fold('还撞过一个跟版本无关的坑：复现一份参照配方慢了 25%，代码一行没错', INTERP_TABLE) + '''

  <div class="note"><span class="t">升级先普查</span>这一讲两处都是撞上才发现的；建议升级后两头一起做：普查默认值、核清单、程序指纹，跟旧版本逐项比；看见的那一处在代码里兜住。</div>
''' + quiz("升级运行库以后，新的基准步时跟旧的差不多。之前在旧版本上判过「这几条开关没用」，能直接沿用吗？",
           "不能。版本一换，默认放的位置和编出来的程序都可能变：要么重新比一遍编译产物（程序指纹），要么重测。这一讲里，all-to-all 放在哪、一颗核编得多快，都是换版本以后才变的。") + '''
  <p>编译器和运行库，跟数据、配置一样，是要写进实验记录的条件。</p>
  </details>
</div></section>
'''

V300_TABLE = mini("tab-v300", "定稿后 300 步：三条曲线两两比",
    ["比的是", "lm loss 带符号平均（逐步相对差）", "说明"],
    [("定稿 对 长文起点", "«V300_FINAL_VS_START»", "全部改动（性能 ＋ 保留的三处 BF16）"),
     ("定稿 对 参考写法版（同一套执行方式，12 处精度写法全照参考实现）", "«V300_FINAL_VS_REF»", "差几乎都在那三处 BF16 上"),
     ("执行方式 对 长文起点（两边精度写法相同）", "«V300_STACK_VS_START»", "只有性能改动：在噪声里")],
    ["实测：三条曲线在同一个作业里跑，取第 1–299 步；三条斜率（每 100 步）的 95% 区间都含 0。三条都 0 个 token 被丢、0 个非有限值；整步回放起点 1 次（所需缓冲 4.07 倍）、定稿 0 次。",
     "还没解释的一处：只开梯度整体 BF16 时，第 0 步前向的 loss 就差 −6.3e-5；按理梯度的精度只影响反向，原因还没查。"])

INIT_TABLE = mini("tab-init", "第 0 步就差 «INIT_RBG_D_T»：差在初始权重，不在计算",
    ["初始化用的随机数", "对照", "换专家权重的切法"],
    [("按切分各自生成（快）", "基准", "比对照高 «INIT_RBG_D_T»"),
     ("跟切分无关", "基准", "逐位相同（第 0、1 步）")],
    ["实测：同一批数据、同一个随机种子，第 0 步还没有更新过参数。训练默认用的随机数生成器为了快，在每个设备上按自己那一份各自生成；换了切法，同一个种子生成出来的初始专家权重就不一样。换成跟切分无关的生成方式（按全局位置生成、跟切分无关；原来那种更快）重跑这一对，第 0、1 步的 loss 和梯度范数逐位相同，从第 2 步起才分开。",
     "推论：用前一种初始化跑的两条 200 步曲线（换切法那条平均高 0.0034），两边起点就不同，不能当数值证据用。"])

ROUND_TABLE = mini("tab-round", "",
    ["", "前向、反向", "优化器"],
    [("两边都不开强制舍入", "逐处相同", "省掉的位置换了：对照 «FR_BASE_ELIDED» 处在正交化里面，换切法 «FR_A_ELIDED» 处在正交化的输出"),
     ("两边都开强制舍入（先补上强制舍入漏掉的正交化输入那一下）", "逐处相同", "逐处相同：被省掉的舍入，两边差 0 处")],
    ["实测（离线编译产物）：被省掉的舍入，是代码里写了要舍成 BF16、编译器融合时省掉的那些（专题八 §5.4 的「省舍入」）。两份程序融合得不一样，省掉的位置就不一样；不先让两边都真舍，比出来的差分不清是改动的还是融合的。",
     "第一次两边都开强制舍入时，换切法那边还多 «FR_EXTRA» 处，都在正交化的输入转 BF16 那一下：强制舍入没覆盖到；补上以后重扫，差 0 处（两条线各自独立扫过一次）。",
     "强制舍入只在比对时开，生产不开。开了步时也没变：同一个作业里关 «FR_OFF_T» 秒、开 «FR_ON_T» 秒，没看到变慢（这组在另一个底座上量，只说明不拖慢，不当收益）。"])

# 11.4 Pallas 核报的耗时估计与通信重叠（定稿之后；数据见 topic08b_numbers.py 的 CE_*）
CE95 = ('''
  <h3>11.4　回头再查那颗核：调度器凭什么把括号排空</h3>
  <p class="station">定稿之后第二、三步 · 对照 ＝ 定稿之后第一步，«CE_CTL_T» 秒</p>
  <p>这颗融合核，这一讲见了四回：短文慢 2.0%，长文单开快 1.1%，叠上暂存上限基本没快，叠在少重算的配置上慢 7.8%。</p>
  <p>再单加一次，一步变成 «CE_IHC_T» 秒，<b>慢 10.6%</b>。最大的一笔又在专家权重收集上：拼好的 gate/up 那条（专家 FFN 第一层的两块权重），每步露出从 41.5 毫秒涨到 290.5 毫秒。</p>
''' + fold('同一颗核见的五回：结果跟着它周围有没有东西可盖走', '''  <table class="t9"><thead><tr><th>条件</th><th>一步</th><th>为什么</th></tr></thead><tbody>
  <tr><td>短文（第四节）</td><td>慢 2.0%</td><td>一条梯度规约的完成点被挪到注意力反向之前，没东西盖</td></tr>
  <tr><td>长文，单开（11.1，对照 4.788 秒的配置）</td><td>快 1.1%</td><td>注意力长，等待被盖住，省下的计算兑现了（推断）</td></tr>
  <tr><td>长文，叠在暂存上限上（11.1）</td><td>基本没快</td><td>省 «STACK_SAVE_MS» 毫秒计算，规约多露 «STACK_RS_MS»、同步集合多等 «STACK_AR_MS»</td></tr>
  <tr><td>长文，叠在少重算的配置上（11.2）</td><td>慢 7.8%</td><td>三条专家权重收集的发起排到了紧挨着完成</td></tr>
  <tr><td>长文，定稿之后（11.4）</td><td>慢 10.6%；不报耗时快 3.8%</td><td>括号又排空了，原因就在下面</td></tr>
  </tbody></table>
  <p>11.2 换一个底座重测（两次都在换专家切法的支线底座上）：«IH_CTL2» → «IH_S2» 秒，也是慢 7.8%。限制同时在飞的收集条数，两种取值编出来跟原来一字不差，是空操作。</p>
''') + '''
  <p class="deept"><b>调度器怎么知道一样活要多久</b>　Pallas 核自己报</p>
  <p>编译器生成的计算它自己估；Pallas（JAX 里手写 TPU kernel 的工具）写的核是黑盒，只看写核的人在 <code>pl.CostEstimate</code> 里填的运算量和读写字节。<b>不填的核，按几乎不花时间算（从调度导出看）。</b>这颗融合核填了。</p>
  <p><b>第一步，查报得准不准。</b>没有一样准。</p>
__FIG_CERATIO__
  <p><b>第二步，看调度器排的时间线</b>里 gate/up 收集的括号：</p>
__ANIM_CEBRACKET__
__FIG_CEBRACKET__
  <p>对照的括号里排进 10.4 毫秒计算；换上融合核只剩 0.48，按实测调准报的耗时还是 0.55；<b>什么都不报</b>，回来 11.9。差在「报没报」，不在「准不准」。</p>
  <p><b>第三步，上卡，八格：</b></p>
__FIG_CECELLS__
  <p>融合核不报耗时那一格 «CE_IHC0_T» 秒，比对照快 3.8%：几条专家权重收集多露出的约 300 毫秒全回来了。已批准进推荐配置。</p>
''' + fold('校准那几格：读数', '''  <p>把专家矩阵乘和注意力核的估计按实测校准，调度器自己算的整步从 «CE_SCHED_CTL» 毫秒变成 «CE_SCHED_CAL» 毫秒，落到对照实测的四秒出头附近；这一格自己上卡却是 4.474 秒。</p>
  <p>另外两格：只把小核收集的延迟估计调到约 1/3，慢 5.8%；两样一起，慢 6.1%。</p>
__FIG_CECELLS_B__''') + '''
  <p>这一版编译器在主调度器之前还有一步，专给通信找搭档（这里叫层调度器）。</p>
  <p>编译产物里：报了耗时的核才会被选作搭档，收集的完成点就钉在它旁边。</p>
__FIG_CELAYER__
  <p>融合核报了耗时，就成了两条专家权重收集的搭档，完成点被钉在层体最前面；权重要到后面的专家矩阵乘才用，主核却在这里停下来等，括号是空的。</p>
''' + fold('不报为什么就好了，调准为什么没用', '''  <p>四颗融合核各报的耗时换算下来只有 0.07 到 0.18 毫秒。</p>
  <p><b>不报</b>，融合核不被选作搭档，收集第一次碰上计算是矩阵乘那一层，完成点回到用数据的地方，上游 11.9 毫秒的计算都进了括号。报的耗时调准了，它照样被选作搭档，所以调准没用。这两件都能在最终编译产物里直接读到：每条收集的完成点跟哪颗计算分在同一个调度组。</p>''') + '''
  <p>配搭档只看依赖层次和单颗核的估计，<b>不看括号里攒下的计算够不够盖住这条通信。</b>「融合核不报耗时」是绕开了这个缺陷，不是原理上对了。</p>
''' + fold('校准那几格为什么也慢', '''  <p>校准那几格更怪：调度器自己估的整步落到了实测附近，上卡却<b>慢了 9.4%</b>。</p>
  <p>同一条规则：只改估计、不动门槛，原来不报耗时的 token 搬运核补上估计以后也被选作搭档，收集的搭档前移到搬运核和小的矩阵乘上（编译产物里读得到），括号被排短。</p>''') + '''
  <p><b>最后是正路。</b>所有核照实报耗时，门槛（报的耗时低于它的核，不会被选作搭档）提到 3 毫秒：专家权重收集（64 片上）没有搭档，完成点贴着用数据的矩阵乘；小核收集的延迟估计乘 0.32。</p>
  <p>门槛从默认扫到 10 毫秒：</p>
''' + fold('延迟估计为什么乘 0.32', '''  <p>小核收集的延迟估计乘 «CE_AG_MULT»。调度器估 16.2 毫秒，物理上乘 0.5 得 8.1、对上实测约 8.2；0.32 是判据扫出来更好的值：比物理值还小，等于把收集估得更短，开始点就放得更晚，同一时间挤在小核车道上的通信变少。11.2 那次往大调只救回约六分之一，是因为那时门槛默认、融合核在当搭档；这里门槛 3 ms、收集没有搭档，调小让发起放晚、少挤车道（推断）。同一颗小核里的排队，编译器是按串行队列排的（从调度导出看）；没对上的更可能是同时占两颗小核的集合通信，它们的排队没被算准（推断）。这里的 16.2 是调度器的估计，跟每层图里专家梯度规约的 16.2 毫秒无关。</p>''') + '''
__FIG_CETHRESH__
''' + fold('这条门槛曲线怎么读', '''  <p>64 片和 128 片两种拓扑形状一样：默认门槛最差，搭档又是融合核，比当时的推荐配置还慢；0.75 到 1 毫秒是一个平台，搭档跟推荐配置一样是矩阵乘；3 毫秒最好；6 毫秒以上所有核都被挡在外面，退回推荐配置的水平。39 层复核了排在前面的几格，排序跟 4 层一致，3 毫秒那格排第一。</p>''') + '''
  <p>判据（按实测耗时在 CPU 上重放）把 3 毫秒那格排第一，<b>同一台机器上只快了 1.0%</b>，30 步逐位相同，已批准进推荐配置。</p>
''' + fold('判据排第一，上卡为什么只快 1%', '''  <p>判据也是模型，没装进去的瓶颈，调对一处就会在那里冒出来。</p>
  <p>上卡读数：同一台机器上 «CE_TH_ONCARD_CTL»（含 11.5 编译改动）→ «CE_TH_ONCARD» 秒。</p>
  <p>判据只用来粗筛：门槛从 3 再调到 2.5 毫秒，判据预测再快约 5%，上卡反而慢 4.0%；最后都要靠上卡定。</p>
  <p>判据只用来粗筛、排除明显差的组合，在当前最优附近连只调门槛都会看错：门槛从 3 毫秒再调到 2.5 毫秒，判据预测再快约 5%，上卡 3.856 → 4.011 秒，反而慢 4.0%；把专家收集手工钉到某颗小核，判据说会快，上卡三个候选全慢 2.6% 到 8.3%。不管哪类改动，最后都要靠上卡定。剩下的空间也不在调度参数上：每步还有约 1003 毫秒停在完成点上，其中前向 gate/up 收集约 176 毫秒（每层括号里只有约 3.5 毫秒计算，盖不住约 8.1 毫秒的收集）、反向那条约 299 毫秒（排在梯度规约后面）、token 收集约 150 毫秒，要动的是结构：前向收集更早发起、梯度规约分块、MoE 分块（下一步方向，未验证）。</p>
  <p>不改代码还剩一条路：小核车道上除了通信，还排着数据布局的拷贝。把「数据布局拷贝交给小核」的那个编译选项关掉，拷贝回到主核上做：长图文 3.922 → 3.880 秒（−1.1%），逐位相同。<b>跟站 9 是同一条经验：小工忙不过来、师傅还有余量时，把杂活交回师傅也可能更快。</b></p>
  <p>不改代码那条路的另两个读数：一行拼两篇的数据上 −2.0%；只把 token 收集换到另一颗小核，露出只是搬家，合计不变（判据却预测快 6.5%）。</p>
  <p>128 片正常步 «CE_TH_MEM128» GiB，放得下。门槛 4 毫秒那格 4.007 秒，比同一个作业里的对照 3.910 秒慢 2.5%，所以取 3 毫秒；39 层复核时判据把 4 毫秒排在推荐配置前，上卡却慢，判据只筛明显差的，门槛靠上卡定。差在哪：每步主核停在通信完成点上的等待合计 1013 → 1003 毫秒，几乎没变，露出只是在小核的通信之间搬了家：反向上下文并行那条规约少露 254 毫秒，gate/up 专家收集多露约 290 毫秒：它在小核 1 上每层排队约 17 毫秒，排在专家权重梯度规约（两颗小核都占）和别的收集后面；少露的那条规约在另一颗小核上，不在同一条车道。</p>
  <p>判据原来只让钉在单颗小核上的通信占车道。把同时用两颗小核的集合通信也放进车道，专家收集的露出就对上了（推荐配置预测 310、实测约 317 毫秒；3 毫秒那格 621、约 599）；可这样它又算不进规约被盖住的那一截，反过来预测慢约 3%。真实情况在两种模型之间。</p>''') + '''
''' + fold("这条线是怎么扫出来的：只在 CPU 上编，不用每格上卡", '''  <p>每格只在 CPU 上离线编译，再拿实测的每条指令时长按最终程序的顺序回放（客观判据，怎么校验的见上图出处），只用来排名。模型用 4 层代替 39 层，反向层体里的搭档完全相同，一格编译约 «CE_L4_S» 秒，39 层在编译机上挤着编要 15 到 25 分钟。</p>''') + '''
''' + fold("这一节每个说法的证据", mini("tab-cefacts", "这一节每个说法的证据",
    ["", "说法"],
    [("上卡实测（八格）", "融合核报耗时 +10.6%，不报 −3.8%，几格校准 +4.8% 到 +9.4%；gate/up 收集每步露出 41.5 → 290.5 → 不到 14 毫秒；报、调准、不报三格逐位相同"),
     ("编译产物", "报了耗时，收集的完成点和融合核分在同一个调度组，括号里只排进 0.48 毫秒；调准了还是 0.55；不报，和矩阵乘同组，排进 11.9 毫秒；校准那几格，搭档前移到 token 搬运核和小的矩阵乘"),
     ("预测", "所有核照实报 ＋ 门槛 3 毫秒 ＋ 延迟估计 ×0.32 整步最好（4 层两种拓扑、39 层复核排序一致，39 层预测 −6.3%）；128 片拓扑那条借用 64 片的通信时长，只看形状"),
     ("上卡实测（正路）", "3.907 → 3.868 秒，−1.0%，逐位相同；等待合计 1013 → 1003 毫秒，规约少露 254、专家收集多露约 290"),
     ("实测拆账", "专家收集在小核 1 上每层排队约 17 毫秒，排在专家权重梯度规约后面；把多核集合通信放进车道的判据，专家收集露出对得上"),
     ("实测拆账（拷贝交回主核）", "主核多花约 52 毫秒，小核车道上的露出少约 77 毫秒"),
     ("GPU 对照", "GPU 上方向常相反：通信占 SM，大家想把活挪出 SM；TPU 的小核是独立的一条队，排满了才成瓶颈"),
     ("没单独重测", "11.2 那一格（少重算的配置）没有单独去掉估计重测，按同一条规则解释")],
    ["上卡：八格各在不同的常驻机器上（跨机噪声约 0.4%），30 步取第 13–20 步。编译产物：离线编译导出的调度时间线和最终程序里的调度分组。预测：客观判据，见上一段。"])) + '''
''' + fold("这一格怎么过准入：两道轻检查", '''  <p>融合核本身对原来的写法就不逐位（30 步 loss 最大相对差 9.7e-5，核里的累加顺序不同），所以「融合核 ＋ 不报耗时」按第十二节的两道轻检查判，对照取上面那个 «CE_CTL_T» 秒的配置：</p>
  <ul>
  <li>扫舍入有增删：原来的写法里有 54 处写了舍成 BF16、被编译器融合时省掉、实际按 FP32 往下传；核里照代码写法真舍。累加精度两边都是 FP32，差别只在舍不舍。推断核的写法更接近 GPU 上逐算子落 BF16 的语义，没用 GPU 核过。</li>
  <li>短跑 30 步：lm loss 逐步相对差带符号平均 +4.8e-6、平均绝对值 3.7e-5、单步最大 1.0e-4；同一套程序只改执行方式的副本是 +1.4e-5 / 2.7e-5 / 6.6e-5，同一量级。第 0 步就差 +1.8e-5，前向已经不同。</li>
  <li>舍入有增删，按规矩算改数值，方向是回到代码写的舍法；负责数值的人批准进推荐配置，条件是 128 片全量放得下：离线编过，正常步 88.57 GiB。</li>
  </ul>''') + quiz("你写了一颗 Pallas 核，按实测把耗时估计校准准了，调度器自己估的整步也落到了实测附近。能直接上线吗？",
           "不能。耗时报上去，这颗核就可能成为某条通信的搭档，把完成点拽到自己旁边，括号就空了，调准也救不回来（这一讲融合核那格调准了还慢 4.8%–9.4%）。先看最终程序里通信的搭档是谁、门槛有没有把小核挡在外面，再上卡比报和不报两格，以步时为准。") + '''
''')


# 11.5 编译时间（定稿之后；数据见 topic08b_numbers.py 的 AOT_*）
def _aot_oncard():
    if N.AOT_ONCARD_FINAL is None:
        return "⏳ 上卡（同作业 30 步）：最终候选的步时和逐位结果还没出，出数后补在这里。"
    return ("上卡（同作业 30 步，最终候选 ＝ 同形批量 ＋ 视觉塔 scan）：对照 %.3f 秒，最终候选 %.3f 秒（%s%%，在常驻机器之间约 0.5%% 的噪声带边上），%s；300 步 lm loss 对推荐配置带符号平均 %.1e，执行噪声量级。已批准进推荐配置。" % (
        N.AOT_ONCARD_CTL, N.AOT_ONCARD_FINAL, ("%+.1f" % ((N.AOT_ONCARD_FINAL / N.AOT_ONCARD_CTL - 1) * 100)).replace("-", "−"),
        "30 步逐位相同" if N.AOT_ONCARD_BITWISE else "不逐位，30 步 loss 差在执行噪声量级", N.AOT_300_VS_V4)).replace("e-06", "e-6")


CE96 = ('''
  <h3>11.5　编译时间：一格从 1522 秒到 181 秒</h3>
  <p class="station">定稿之后 · 工具</p>
  <p>每一刀都要先离线编译、看产物。</p>
''' + fold('时间花在哪：程序太大', '''
  <p>半层一格 89% 的时间在 XLA 编译里，编译时间跟着程序大小走。解码器的层是用 scan 写的，39 层变 78 层，循环体一条指令都不多；可 128 片编一格还是半层的 2.4 倍。增长全在循环外最大的那一段程序里：优化前这一段半层 61.0 千条指令、128 片 109.8 千条（整个程序见图右栏 86.8／143.4 千条），其中约八成是优化器。</p>
  <p><b>Python 的 for 和 JAX 的循环，编出来不一样。</b>JAX 先把函数在 Python 里跑一遍、记下每个运算（trace）。Python 的 for 在 trace 时真的跑 N 遍，每一遍都原样记进程序；<code>lax.fori_loop</code>、<code>lax.scan</code> 只记一份循环体，编译器通常也只编这一份。</p>

  <p>半层一个程序里正交化被调用 «AOT_NS_CALLS» 次，约 «AOT_NS_VIT» 次是视觉塔的单块矩阵。</p>
''') + '''
__ANIM_LOOP__
  <p>这个模型有两处被 Python 展开：视觉塔 20 层用 Python 的 for 一层层调；优化器对每个参数叶子各生成一套计算，牛顿迭代 5 步又是 Python 的 for。视觉塔每多一层，优化器就多一整套代码。</p>
__FIG_AOT__
  <p>先不动模型代码：正常步和回放步（缓冲装不下时整步重跑的那一步）分两个进程同时编，半层 «AOT_HALF0» → 361 秒，128 片 «AOT_FULL0» → 898 秒，产物逐字节相同。再试三刀：牛顿迭代改循环、同形参数叠成一批、视觉塔改 scan（图上最后两行）。视觉塔一改，128 片和半层一样快：程序一样大了。</p>
''' + fold('第一刀为什么没收', '''  <p>单开它，一步 3.928 → 4.016 秒（+2.2%），优化器里两组收集多露出约 72 和 41 毫秒、all-reduce 多等约 17，主核一步净长约 86 毫秒。展开写法下，调度器能把不同块、不同叶子的牛顿迭代交错排，让一块的通信藏在另一块的计算底下；改成循环，不同迭代之间就交错不起来了，这些重叠就没了。</p>''') + '''
  <p><b>采用的是后两刀：128 片一格 1522 → ''' + str(N.AOT_FINAL_COMPILE[1]) + ''' 秒</b>，三分钟出头（半层 ''' + str(N.AOT_FINAL_COMPILE[0]) + ''' 秒）。上卡快 0.5%，不逐位、在噪声里，已批准进推荐配置。</p>
''' + fold("三刀各自动没动数值、上卡结果", mini("tab-aotnum", "三刀各自动没动数值",
    ["改动", "逐位吗", "为什么"],
    [("两个程序分进程同时编", "逐字节相同", "程序没变；回放步的可执行文件只差 3 处模块编号"),
     ("牛顿迭代改 JAX 循环", "不逐位", "舍入点有增删：展开写法里编译器能把相邻两步融在一起、省掉中间那次舍成 BF16；循环每步都要落回 BF16 的循环变量。CPU 上强制每处都舍，两种写法逐位相同"),
     ("同形参数批量正交化", "不逐位", "累加顺序变了：原来矩阵乘的规约维切在多张卡上，叠成一批后每张卡拿整块矩阵算"),
     ("视觉塔 scan", "初始化逐位相同", "层还是按原顺序一个个建，随机数流不变；CPU 小模型上前向逐位相同，卡上融合变了，最终候选整体不逐位、在噪声量级（见下）")],
    ["实测：离线编译产物逐字节比对；舍入增删按优化后程序里牛顿迭代的 FP32→BF16 舍入数（按执行次数）«AOT_NS_ROUND_T»。", _aot_oncard(),
     "第一道轻检查（扫舍入增删）：最终候选有 3 处增删，视觉塔 GELU 反向 1 处、正交化 2 处，都是代码里写了舍成 BF16、融合变了以后被省掉的集合跟着变，算法不变；按先例接受。"])) + '''
''' + fold('副作用在显存：视觉塔 scan 让峰值挪到 loss 段', '''
  <p>视觉塔改成 scan 以后，调度变了：三份 BF16 专家权重副本（每份 «AOT_MEM_COPY_GIB» GiB）的存活区间跨过了 loss 段，峰值从解码器反向挪到 loss 段。最终候选叠在推荐配置上，半层正常步 «AOT_FINAL_MEM_T» GiB，多约 4.5 GiB；128 片 «AOT_FINAL_MEM128_T» GiB，仍在上限 94.74 GiB 减 1.5 的余量以内（再叠上门槛 3 ms 那一步离线编是 90.69 GiB，见 11.4）。</p>
  <p><b>先量程序大小，挑大头改成 <code>lax.scan</code> / <code>lax.fori_loop</code>，同形参数叠起来批量算；改完上卡量，变慢的不收（牛顿迭代那一刀就没收）。</b>循环化会动舍入，也可能丢掉跨迭代的通信交错，先查数值、再上卡比。</p>
''') + '''
''' + fold("改编译之前，先量了哪两个数", '''  <p>编译机上十几格挤着编，一格要 33 到 39 分钟。</p>
  <p>为了看清时间花在哪，故意改程序编了两格（不是方案）：优化器换成 AdamW，正常步编译 −41%；视觉塔 20 层减到 10 层，−28%。所以优化器的展开代码约占编译时间的四成，视觉塔每层约 10 秒（正常步程序单独编，基线 345 秒）。另外两件没做：牛顿迭代的流水块改循环只省 1.6%，而那几块是为了让通信和计算交错才展开的；梯度范数、Adam 这些按叶子批量，要多搬约 23 GiB，不划算。</p>''') + quiz("一个模型的解码器用 scan 写了，层数从 39 翻到 78，编译时间却变成原来的 2.4 倍。先查哪里？",
           "数优化前程序的指令数，按 Python 调用栈归类，找循环外最大的那一段程序里是谁被展开了。这一讲是视觉塔逐层写和优化器逐叶展开：视觉塔每多一层，优化器就多一整套代码。改成 scan、批量以后，128 片和半层编得一样快。") + '''
''')

SEC_LONG = sec("s十一", "十一", "换到长文：刀要重新排名") + '''
  <p class="station">编年史 · 衔接② ＋ 站 17–27 · 半层底座，长文</p>
  <p class="lead">接着第四节的站 16 往下走。短文一行拼三十多篇，注意力几乎都被掩码掉了，量不出长上下文的负担。</p>

  <h3>11.1　衔接②：换成长文，同一套刀重新排名</h3>
  <p>站 13 那套配置量两次：短文 «SW2_0» 秒、有效 MFU «SW2_1»%；长文 «SW2_2» 秒、«SW2_3»%。<b>有效 MFU 高，不等于快。</b>从这里起，长文只跟长文比。</p>
''' + fold('长文为什么 MFU 高、步时反而长', '''  <p>步时长了 4.6%，有效 MFU 反而高了将近七个点：长文八成多的行是一整篇，注意力真正要算的配对从占满因果的 «PAIR_FRAC_SHORT»（滤掉长文档以后的短文数据）变成 «PAIR_FRAC_LONG»，有效分子从 «EFF_SHORT» 变成 «EFF_LONG» TFLOP（第二节）。</p>''') + '''
  
  <p>站 17：把短文上调好的那套开关（站 16）原样搬过来，«LONG_START» → «SW2B_2» 秒（−13.5%）。</p>
''' + fold('多出来的时间落在哪：748 毫秒里 743 毫秒在注意力两个 kernel 上', '''
  <p>在叠了前几节几刀的配置上比，长文比短文多出的 «LONG_EXTRA_MS» 毫秒里，«LONG_EXTRA_ATTN_MS» 毫秒落在注意力的前向、反向两个 kernel 上；专家权重那条链反而少露约 «LONG_CHAIN_LESS_MS» 毫秒，又被更长的注意力盖住了（profile 拆账实测；第五节反过来）。</p>
''') + '''
  
__SHOT_LONG__
__FIG_FLIP__
  <p>无效的翻正，有效的变小：片上暂存上限短文上几乎没用，长文上成了收益最大的一刀，就是<b>站 18</b>（−2.3%）。</p>
''' + fold('三把刀各自为什么变了', '''
  <p>在短文上反而慢的那颗手写 iHC 融合核，长文上快了：它省下的计算不再被露出的等待吃光（推断）。在短文上有效的分核，长文上只剩一点：它藏的是那条链，链已经被盖住了。暂存上限在短文上几乎没用，长文上成了收益最大的一刀，就是站 18：«L18_CTL» → 4.678 秒（同作业 −2.3%）。</p>
''') + '''
  
''' + fold('为什么三样叠不起来：融合核省下的计算，在暂存上限之上又变成了等', '''
  <p>长文上先开暂存上限，再叠融合核：按最忙那颗芯片的 profile，融合核和周边一共省了约 «STACK_SAVE_MS» 毫秒计算，可一条规约多露 «STACK_RS_MS» 毫秒、MoE 的同步集合多等 «STACK_AR_MS» 毫秒，省下的被吃回去，整步基本没快（这一格是融合核连同另一项布局改动一起叠的；最忙那颗芯片的 profile 只省 «STACK_NET_MS» 毫秒，整步 4.672 → 4.657 秒，只省 15 毫秒）。省下的计算没落在关键路径上（第五节那条规矩，又一次）。</p>
''') + '''
  '''
PIECE_MUON = '''
  <h3>4.3　小工白跑：优化器只搬该搬的</h3>
  <p>Muon 每步要把动量矩阵（梯度的滑动平均）做几次矩阵乘「正交化」，之前得换一种切法，让每个设备手里是整块矩阵。</p>
  <p><b>第一次</b>（站 7，20 层底座）：编出来的程序把这次换切法拆成沿几个设备轴分三步搬，步尾优化器段露出 651 毫秒；换一种切的顺序，只沿一个轴搬一步，<b>−11.2%</b>。</p>
  <p><b>第二次</b>（站 19、21，半层底座、长文）：搬的份数本身就多了。</p>
  <p class="station">站 19、21 · 修掉优化器白搬的 FP32 主权重（−6.3%）</p>
  <p>站 18 那一格，优化器段要 «MU_SEG_MS» 毫秒，约占一步一成六（本课推导）。Muon 先把动量换一种切法送去「正交化」，再换回来、加到 FP32 主权重（混合精度另存的 32 位权重）上。</p>
  <p>以一块专家权重的 BF16 动量为 1 份，按设计一块只搬两次，共 2 份。</p>
  <details class="foldfig"><summary><b>一块专家权重的三次搬运（静态图）</b>：修前修后各搬几份</summary>
__FIG_MUON__
  </details>
  <p>编出来的程序把 FP32 主权重（一份顶 2 份；ZeRO 里它留在本卡不搬）搬到正交化那边、加完再搬回来：<b>一块搬 5 份</b>，三块都这样。</p>
''' + fold('一份是多少、为什么编译器挑了那一边', '''  <p>1 份是每设备 «MU_MOM_GIB» GiB：一块 8.9 GiB 对设计的 3.56 GiB，三块一步多搬约 16 GiB。代码只标了正交化前后的切法，没说结果回到哪；「加到主权重上」放哪边，编译器挑了正交化那边。</p>''') + '''
__ANIM_MUON__
__SHOT_S19__
  <p>局部修法同一个作业里 4.677 → 4.337 秒（−7.3%），记为站 19；正式修法单独量（另一个作业）−6.3%。</p>
''' + fold('两种修法差在哪', '''  <p>局部修法（站 19）把正交化分几段做，结果按 BF16 换回去。正式修法（站 21）把每块参数自己的切法传进优化器，BF16 结果先钉回去再相加，不再依赖编译器碰巧挑哪一边，换了配置也成立：单独量 «MU_CTL» → «MU_S» 秒，正交化本身一位没动。两个数在同一底座、不同作业上量的，正式修法少快约一个点，原因没拆；选它是因为不靠编译器碰巧挑哪一边。</p>''') + '''
  
  <div class="note"><span class="t">少搬字节之前，先查有没有白搬的</span>查法：按精度合计编译产物里通信的字节，对设计份数。延伸阅读第九节那条链要改精度才能再短；优化器这两趟不用改，它本来就不该搬。</div>
''' + fold('怎么查出来的、还有哪些同类：沿编译产物追操作数；另一类权重用「全收再切」也在白搬', '''
  <ul>
  <li>按精度合计：整步 all-to-all 里 FP32 的（38 条，含专家以外的权重）有 ''' + str(N.MU_F32_A2A[0]) + ''' GiB；主权重按设计留在本卡，这一项应是 0（修后正是 0）。</li>
  <li>按参数分组拆优化器段：专家那一组约 420 毫秒，小核上那九条 all-to-all 合计跑 307.5 毫秒（FP32 的每条 41.0、BF16 的每条 20.5），主核停着等其中 «MU_A2A_WAIT_MS» 毫秒。在编译产物里把这几条 all-to-all 沿操作数往上追：一条 FP32 的，输入就是参数本身，不是动量。</li>
  <li>按头切开的另几类权重（路由、注意力投影的分头块）走另一条路：FP32 的主权重和动量，用「一大组设备全部收齐、再各留一份」的方式搬。同一个修法一起去掉，整步 FP32 的 all-gather 从 18.19 降到 0.53 GiB（少约 97%），整步 all-to-all 字节 29.59 → 12.52 GiB，峰值显存 89.17 → 81.89 GiB（少约 8%，半层底座；128 片全量上省 0）。</li>
  <li>显存省的这一截只在半层底座成立：在 128 片全量（78 层）上离线编，修前修后峰值几乎一样（96.04 对 96.06 GiB；这是没加 128 片版本那项视觉塔逐层重算时的离线峰值，只用来比修前修后，加了以后全量正常步约 89 GiB）。半层底座的峰值在优化器段，正好被这一刀削掉；全量的峰值在反向开头的激活上（离线编译产物），优化器段本来就不是最高点（第三节 3.3）。</li>
  <li>两个不改代码的配置项（把正交化分成几段做、分块做）也能去掉一部分，实测快 2.2% 和 1.8%；改代码把结果钉回参数切法的这一版最干净。</li>
  <li>数值：第 0、1 步 loss 逐位相同，从第 2 步起末位不同：正式修法差约 5e-4（局部修法第 2 步 1.1e-4）。改的是在哪一边相加，不是算法，按第九节那张表处理；怎么判，第十二节讲。</li>
  </ul>
''') + ''''''
SEC_LONG += '''

  <h3>11.2　少重算一步；再砍一截，收集露出来</h3>
  <p class="station">站 20 · 注意力的输出投影存下来、反向少重算一步· 4.342 → 4.251 秒（同作业 −2.1%）</p>
  <p>同一个改动在短文上慢 3.7%，长文上快了（推断：长文上重算注意力更贵）。</p>
  <p><b>那再砍一截呢？</b>第四节那颗融合核放到一个同样少重算的配置上，主核又少算约 «IH_COMPUTE_SAVED» 毫秒，一步却<b>慢了 7.8%</b>。</p>
__ANIM_AGWIN__
__SHOT_AGWIN__
__FIG_AGWIN__
  <p>反向重算前要先把这一层的专家权重再收一遍。原来这三条收集的括号里夹着 7 到 15 毫秒的计算，藏得住。</p>
''' + fold('括号塌了，露出多少', '''  <p>重算段变短以后，调度器把发起排到了紧挨着完成，括号里只剩不到 1 毫秒，主核每条停下来等将近 4 毫秒；各层都这样，整步专家权重收集的露出从 «IH_AG_EXPOSED_0» 涨到 «IH_AG_EXPOSED_1» 毫秒，比主核省下的那一百九十毫秒还多，一步反而慢 7.8%。</p>''') + '''
''' + fold('能不能让调度器早点发起', '''  <p>告诉它这类收集更慢、要早发，括号确实宽了一点，可要救的 «IH_KNOB_GAP» 毫秒只回来 «IH_KNOB_BACK»，约六分之一。这颗核不进编年史，是一条旁线。</p>''') + '''
  
''' + quiz("一个改动让主核少算了 190 毫秒。上卡之前，你先看什么来预判步时会不会变快？",
           "先看这段计算原来是不是在盖着某条通信：拿掉它以后，那条通信的发起和完成之间还夹着多少计算。这一讲里同一颗核，长文上单开快 1.1%，叠在少重算的配置上，三条专家权重收集没东西盖，慢 7.8%。") + '''
  <p class="bridge">之后七站到定稿 4.116 秒（站 27，有效 MFU 24.18%）；定稿之后再抠三步（路由先挑 top-k 再收集、融合核不报耗时、调度门槛），到 3.9 秒、有效 25.9%（长图文）。编译从 25 分钟压到 3 分钟，靠视觉塔改循环、同形参数叠成一批。</p>
  <details class="foldfig"><summary><b>里面有：最后七站逐站、核报耗时怎么让括号变空、编译一格 1522 → 181 秒、梯度改回 FP32（展开阅读）</b></summary>
  <h3>11.3　最后七站到定稿</h3>
  <p>再四刀快了三个多点（正式修法、空块不空转、权重逐层转 BF16、先拼后收）；最后三站是精度修正（精度写法：代码里每处中间结果存 16 位还是 32 位），不为提速。</p>
''' + fold('站 21–26 逐站：做了什么、快了多少', '''
  <p><b>站 21 · 再加正式修法 · 4.259 → 4.225 秒（同作业 −0.8%）· 有效 MFU 23.56%</b></p>
  <p>回到主线：在站 20（已含局部修法）之上再加正式修法（4.3 讲过）。</p>
  <p><b>站 22 · 注意力反向 kernel 不再为空块排空转的计算步 · 4.225 → 4.192 秒（同作业 −0.8%；换一批机器复测 −1.1%）· 有效 MFU 23.75%</b></p>
  <p>站 8 跳掉的空块，反向 kernel 的网格里还留着计算步、照样空转；去掉以后又快 0.8%。</p>
  <p><b>站 23 · 专家权重在层循环里逐层转 BF16 · 4.190 → 4.178 秒（同作业 −0.3%；长文没有量同作业尺子；规则是变化在 ±0.5% 以内记没有收益，量级同 11.5 常驻机器间约 0.5% 的噪声带；它在规则内）· 有效 MFU 23.83%</b></p>
  <p>为显存不为步时：BF16 副本不再跨整个反向活着，省约 3 GiB。</p>
  <p><b>站 24 · 专家两份权重先在 BF16 里拼好再收集 · 4.174 → 4.094 秒（同作业 −1.9%；30 步逐位相同）· 有效 MFU 24.32%</b></p>
  <p>运行时每层要把专家两份权重拼成一块（前向、反向重算各一次）；改成先在 BF16 下拼好再收集，每层收集和梯度规约各少一组。到定稿为止最快的一站。</p>
  <p><b>站 25 · 精度修正：两处归一化恢复 32 位 · 4.094 → 4.097 秒（步时持平；同作业关掉这两处 4.102 / 4.099 秒）· 有效 MFU 24.30%</b></p>
  <p>对齐短跑里 loss 越跑越偏（300 步带符号平均 +6.8e-5）；归一化层两处恢复 32 位，回到执行噪声量级（−1.7e-5），步时不变。快的那一版先要是同一个模型。</p>
  <p><b>怎么定位到归一化层</b>：每天拿参考实现跑一段短跑比 loss（对齐短跑），差不是来回抖，而是越跑越偏。从全 32 位的对照出发，一组一组切成 BF16 二分（只切缩放那一键的格没跑到，元凶靠排除法定），偏移落在归一化层（RMSNorm）上：前向先把归一化结果舍成 BF16，再乘一个 BF16 的缩放，一个数舍了两次。判据是 300 步带符号平均的绝对值 ≤ 2e-5。</p>
  <p><b>站 26 · 前向精度写法改回跟参考实现一致 · 4.097 → 4.108 秒（同作业对照 4.099 / 4.104 秒，+0.2%）· 有效 MFU 24.23%</b></p>
  <p>新规矩：除了梯度 BF16，精度写法都回到参考实现的写法；前向三处改回 32 位（起作用的只有输出层），代价约 0.2%。</p>
''') + '''
  <p class="station">站 27 · 梯度四处精度写法也改回参考实现（定稿） · 4.110 → 4.116 秒（同作业 +0.1%）· 有效 MFU 24.18%</p>
  <p><b>看到</b>：梯度那一组还有 6 处精度写法跟参考实现不同；四处便宜，两处贵：专家权重梯度 ＋4.0%、路由梯度 ＋3.0%。<b>判断</b>：便宜的四处改回，贵的两处先留着。</p>
''' + fold('那两处为什么贵', '''  <p>六处是一处一处单独改回 32 位、各量一格量出来的；便宜的四处各 0 到 0.4%。路由那一处贵得有意思：它自己的计算反而少 5 毫秒，露出的专家权重收集等待却多了 «G6_ROUTER_WAIT_MS» 毫秒。开了它以后，编译器把下一层专家权重的收集和 token 的收集合成了一个异步收集，token 要等路由算完，权重收集也跟着被拖晚（第四节那条规矩又一次：先看通信排到哪去了）。专家权重梯度那一处，多出的时间大半在反向：按专家算权重梯度的 kernel 输出 BF16，要单独转一次 FP32 才能交给 FP32 的规约，剩下的是规约字节翻倍（离线定位）。</p>''') + '''
  <p>同作业累计快约四分之一（5.556 → 4.116 秒）；200 步长跑 4.192 秒。</p>
''' + fold("短格 4.116 和长跑 4.192 为什么不一样", '''  <p>定稿那时对外报的 200 步长跑 «RUN200_S» 秒、有效 MFU «RUN200_MFU»%， 0 次整步回放、0 个 token 被丢。</p>
  <p>长文这一段在定稿那个作业里重测起点是 «LONG_START_SAMEJOB» 秒。上面的 4.116 秒是 30 步的短格（同作业比改动用这个口径）；长跑取第 5–199 步平均，所需缓冲最大 «RUN200_BUF» 倍（缓冲是 4 倍）。长跑比短格慢约 2%：短格取的第 13–20 步，MoE 最忙专家的负载比还低；长跑约第 40 步以后负载比升高、之后走平。（站 22 也是 4.192 秒，是巧合，不是同一格。）长文的 200 步长跑（定稿之后第三步那一版）：«CURVE_RUN200_S» 秒、有效 MFU «CURVE_RUN200_MFU»%（11.4）。</p>''') + '''
  <p>定稿之后又加了三步，长跑过了有效 25%（25.22%）：① 路由先挑 top-k 再收集（4.082 秒，−0.9%），另两步在 11.4。</p>
''' + fold("离 25% 差多少、128 片放不放得下", '''  <p>定稿时离有效 25% 还差一截；定稿之后第二步 30 步短格过线，第三步长跑也过了；128 片全量：页首那一版没上卡；之后又一版用 128 片专用的配置上卡 7.35 秒、有效 26.8%（同一份产物复跑 11 次逐位），层数翻倍、步时约是半层 3.865 秒那一版（11.6）的 1.9 倍，有效 MFU 跟半层持平；这份配置比半层多一项视觉塔逐层重算。再放到 256 片，同配置的扩展效率起初只有 94%：查下来是分母的问题，128 片那份靠一个编译器开关（规约跨层流水）拿了约一成，这个开关在 256 片上编出来是空操作；另有几条权重梯度在 256 片上从小核异步规约退化成主核同步的整份全规约，改成显式的 reduce-scatter 以后，同配置约 101%。<b>扩展效率先问分母是哪份配置</b>，再看产物（第十节）。编译改动（11.5）叠在调度门槛那步的对照里，不单算一步。</p>
  <p>路由先挑 top-k 再收集，跟站 2 带过、站 5 跟另两项打包一起去掉的是同一个开关，当时没单独量过，长文上量出了收益。</p>
  <p>按长文的有效分子推，25% 要 约 3.98 秒（1148.2 ÷（0.25 × 1155））（这几格的有效 MFU 是作业自己报的，拿 1148.2 反推会差 0.04 个百分点以内），定稿按短格还要再降约 3.4%（约 139 毫秒），按长跑口径约 5.1%（约 215 毫秒）。定稿之后第二步 3.931 秒（25.33%）短格过线，它的 200 步长跑 4.018 秒（24.74%）还差约 1.0%（约 41 毫秒）；第三步短格 «CURVE_END_S» 秒，200 步长跑 «CURVE_RUN200_S» 秒（25.22%），长跑也过了线。128 片全量的版本只在它上面多加一项视觉塔逐层重算：正常步 88.99 GiB，离余量线（上限 94.74 减 1.5）还有 4.25 GiB（定稿之后第二步那一版是 88.57 GiB、余 4.67 GiB；第三步 90.69 GiB，余 2.55 GiB）。各格的有效 MFU 用各自窗口那几步的分子，按 1148.2 折算会差 0.04 个百分点上下；显存为什么要在全量上单独编，见 3.3。</p>''') + '''
''' + fold('128 片全量版本的两个显存旁证：省显存的开关不是越多越好', '''
  <p>视觉塔逐层重算：半层底座上步时 +1.0%，换来全量上放得下。三个省显存的开关（含视觉塔逐层重算）一起带上，半层底座上慢 11.5%，全量峰值只比单开视觉塔重算低约 0.2 GiB，所以不带。省显存要先在全量上看峰值卡在哪一段，再挑对症的那一项。</p>
''') + '''
  
''' + fold('按关键路径挑的三个候选，只兑现了一个：拆账告诉你时间花在哪，不告诉你改了会不会变短', '''
  <p>同一份关键路径拆账挑出三个候选，同一个作业里各自对站 23 重编的对照（4.174 秒）量：先拼后收 −1.9%（就是站 24）；激活函数只算有效行的专用核 4.182 秒，+0.2%，持平；注意力前向的计算块改小，4.269 秒，慢 2.3%。块形状一变，搬运跟着变，跟第十节「离线数指令看不到搬运」是同一类：必须上卡。</p>
''') + '''
  
''' + fold('又一例「换了条件就要重测」：同一个改动在短文上慢 1.0%', '''
  <p>先拼后收在短文上量过：4.052 → 4.091 秒（同一台机器），慢 1.0%，当时判为不要；换到长文，快 1.9%。长文上最忙芯片的关键路径里有约 247 毫秒的运行时拼接，先拼后收兑现了 80 毫秒（实测）；短文上它不在关键路径上（推断）。</p>
''') + '''
  

  
''' + CE95 + CE96 + '''
  <h3>11.6　换成 FP32 梯度：变换挑配置，旧开关会醒</h3>
  <p class="station">定稿之后 · 把保留的三处 BF16 梯度改回 FP32 · 半层底座、长图文，同作业 24 步</p>
  <p>一步 3.865 → 4.644 秒，多出的几乎全是反向里等通信（规约字节翻倍）。3.865 是页首之后又一版推荐配置。</p>
  <p>加一个调度之后改写程序的重叠变换（把通信的发起前移、完成点后移），4.354 秒；再把专家梯度规约钉到小核 0，4.223 秒、有效 MFU 24.05%。</p>
__FIG_FP32G__
  <p>同一个变换加在 BF16 上反而慢 0.68 秒：规约提前挤进同一颗小核的队，挡住反向重收专家权重。早先还有个把专家梯度规约钉到小核 1 的开关，BF16 下不起作用，切到 FP32 才醒，正钉在重收专家权重那颗小核上。<b>换配置时，当前不生效的开关也要重判。</b></p>
''' + fold('这组「FP32 梯度」还不完全是 FP32', '''  <p>按专家算权重梯度的核输出其实还是 BF16，只有跨设备那段是 FP32；修成全程 FP32 后数值变了，步时还没重测。</p>''') + '''
  </details>
  <p class="bridge">修白搬字节那一刀，第 2 步起 loss 就差约 5e-4，不逐位。不逐位的，凭什么说还是同一个模型？</p>
</div></section>
'''

SEC_ADMIT = sec("s十二", "十二", "快了，还是同一个模型吗：准入") + '''
  <p class="station">关卡 · 站 19–21，上线前都要过</p>
  <p class="lead">拿两个改动演示：一个是第四节（4.3）修白搬字节那一刀（站 19／21），一个是一条试过的支线：换专家权重的切法（跟站 1 不是一回事）。不改算法的性能改动不要求逐位，过两道轻检查就行（第九节）；可要比前后，先得知道同一份程序自己跑两次是不是一样。</p>

  <h3>12.1　先查自己：同一份程序，跑出两种结果</h3>
  <p>专题八第十节立过规矩：同一份编译产物、同样的输入和切分，复跑必须逐位相同；不逐位，按三种来源查到根因：输入或环境其实不同（先排除这一种）、竞争（多在自写核里）、硬件出错。</p>
  <p>这次撞上一份不逐位的（开着一个转置开关）：同一批数据跑 30 步，前后 12 次，有 1 次从第 9 步起分叉。</p>
__FIG_RACE__
__ANIM_RACE__
  <p>竞争是谁先做完没定死；它不报错、不是每次都出现，所以靠「开关 × 次数」找：一格只改一样，每格跑几次，数坏了几次。<b>有竞争的配置不当候选，哪怕它更快。</b></p>
''' + fold('开关 × 次数的两个实例：早期程序第 1 步 NaN 3 次 3 中；当前程序一个转置开关 12 次里 1 次分叉', '''
  <p>一份早期程序第 1 步就 NaN，3 次 3 中；每格只加一个开关重编、跑 3 次，强制异步、关预取、限 DMA 都还是 3 次 3 中，只有让优化器那批 all-to-all 改由小核来跑，0 次（Ⓐ）。连加一行日志都能让它消失，因为排的顺序变了，这本身就说明它跟先后有关。</p>
  <p>当前程序没有 NaN，可在换切法那条支线上去掉这两个 all-to-all 开关，9 次里 3 次分叉；专家矩阵乘反向的一个转置开关（试过、没进推荐配置），单开就 12 次里 1 次分叉（Ⓑ）。</p>
''') + '''
''' + fold('去掉那两个开关为什么不要', '''  <p>去掉那两个开关还能再快 0.7%，不要。第十节那批在新版本上默认留在主核同步跑的 all-to-all，交给小核在第四节只兑现了 64 毫秒；它更大的用处在这里。关掉 15.7 那一处以后，去掉这两个开关复跑也逐位，它们已经不是确定性的前提；当时不要，是因为去掉就分叉（9 次 3 次，见上）。</p>''') + '''
  
''' + fold('早期 NaN 那例：当时的头号嫌疑（后来没证实）、转置开关是不是同一类、结局', '''  <p>当时静态分析的头号嫌疑在那份早期程序里：主核上同步执行的一条 all-to-all，输出放进了一块刚释放的内存；那块内存上一个主人是正交化的中间矩阵，它的最后一次读就排在这条 all-to-all 紧前面，中间没有余量。别的设备先跑到这条 all-to-all，把数据写进本机这块内存，本机可能还在读上一个主人，读到半新半旧的数。</p>
  <p>当时看它跟几处现象对得上：坏的是一个设备上一整块专家；只有少数设备坏；坏在第几步不固定；加一行日志以后排序变了，这一对隔开了一百多个位置，就好了；把 all-to-all 交给小核的程序里，这种零余量的复用一对也没有。但始终没在硬件上证实。</p>
  <p>那个转置开关的分叉跟它不是一类：那份程序里零余量的复用是 0 对。一度怀疑是开了它以后，矩阵乘直接去读小核异步收集回来的缓冲；改成先拷贝一份再读，14 次里还是 4 次分叉（还更慢），这个嫌疑作废了。只开在一部分权重上也照样分叉（11 次 1 次）。当时根因没找到，所以它不进推荐配置。</p>
  <p>结局在第十五节（<a href="#s15-7">15.7</a>）：关掉那里查清的那一处以后，主线模型上转置开关复跑 10 次逐位，换切法（含去掉两个 all-to-all 开关那一格）各 5 次逐位、无 NaN，符合同源；早期那份 NaN 程序本身没有重跑，同源仍是推断。</p>''') + '''
  

  <h3>12.2　第 0 步就不同：先查初始化</h3>
  <p>换切法那条支线只换了专家权重的切法，随机种子和数据都一样，第 0 步的 loss 就差 «INIT_RBG_D_T»：还没更新过参数，这个差不可能是累积出来的（白搬那一刀没动切法，起点本来就一样）。</p>
__FIG_INIT__
''' + fold('两种初始化各跑一对，第 0、1 步差多少', INIT_TABLE) + '''
  <p><b>比改动前后，先让两边从同一份初始权重出发。</b>初始权重对齐以后，前向一位不差，差只出在优化器更新上。</p>

  <h3>12.3　逐处比：强制舍入，再短跑比 loss</h3>
  <p>两边都开强制舍入（写了的每一处舍入都真舍）再逐处比，被省掉的舍入差 0 处（换切法那一对）；白搬那一刀短跑比 loss，差约 5e-4，跟借来的参照同一量级，只算旁证。</p>
''' + fold('两道轻检查的细节：逐处比的表、白搬那一刀凭什么接受', '''  <p>第一道轻检查是离线扫一遍被省掉的舍入。两边融合得不一样，省掉的位置就不一样，所以先让两边都开强制舍入：正交化里写的每一处舍入都真的舍，再逐处比。</p>
''' + ROUND_TABLE + '''
  <p>第二道是短跑比 loss（白搬那一刀只做了这一道，上面的舍入扫描拿的是换切法那一对）：它从第 2 步起单步 loss 绝对差约 5e-4，跟借来的参照（换切法那组只改执行方式的副本，约 4e-4）同一量级；口径不同，只算旁证（推断）。接受它的依据是：改的只是在哪一边相加、算法不变（第九节那张表），叠好以后 300 步整体验证在噪声里（12.4）。</p>
''') + '''
''' + fold('换切法那组的旁证：只改执行方式的副本，差多大', '''  <p>这种副本专题八 §10.3 叫 TPU 执行噪声。那组副本 300 步逐步平均绝对差 3.9e-4 到 4.5e-4。</p>
  <p>做法：换切法那一刀和对照都从同一份初始权重跑 300 步，再各配一份只改执行方式的副本（关掉通信与计算重叠的调度，算法不变）。比的是逐步 loss 差的平均绝对值：4.0e-4 是换切法对对照，3.9e-4 和 4.5e-4 是两对副本。这只是旁证，正式判档要回到有 GPU 尺子的对齐设置（专题八）。</p>''') + '''

  <h3>12.4　定稿以后：把所有改动一起再验一遍</h3>
  <p>一刀一刀各自过了关，叠在一起还要再验一次。定稿（站 27）以后，同一个作业里跑三条 300 步的曲线，比逐步 loss 的相对差（取带符号的平均：一边倒的偏移会留下来，来回抖的会抵掉）：</p>
''' + V300_TABLE + '''
  <p>定稿对起点差出来的 −3.5e-5，几乎都来自刻意保留的三处 BF16：只开梯度整体 BF16 的那一格单独量过，就是 −3.0e-5，而且不随步数长。</p>
  <p>这 −3.5e-5 超过了精度修正那几站用的门槛（带符号平均的绝对值 ≤ 2e-5），怎么办？这一步判的是精度，按第九节那张表交给负责数值的人拍板：最后接受了。</p>
''' + fold('为什么接受、代价是什么', '''  <p>后来在定稿之后的配置上把梯度整体改回 FP32 再跑 300 步，对起点的带符号平均：全部步 +2.2e-5，略超 2e-5 线，超出主要来自第 296 步单步离群（那一步差 6.4e-3）；去掉第 296 步是 8.1e-7。回到线内只对去掉第 296 步那组成立，专家权重梯度、路由梯度两处测不出偏差：偏差全部来自梯度整体 BF16。</p>
  <p>最后接受了，依据三条：偏差几乎全来自梯度整体 BF16，这一项当初就是单独批的；方向是 loss 略低，三条斜率的区间都含 0，没有持续漂移；长训时继续盯着。另一面也摆上桌：这三处改回 FP32，定稿要慢约 6.6%（300 步作业里 4.202 → 4.478 秒）；只改回梯度整体那一处，在定稿之后第一版配置上只慢 0.8%（页首之后那一版上是 +13.6%），但 128 片正常步要 95.64 GiB（定稿之后第一版上离线编），放不下；页首之后那一版上，三处全改 128 片 91.46 GiB；再加调度后变换和钉核（11.6 那份配置）是 93.17 GiB，离余量线只差 0.07（后来修成全程 FP32 以后离线约 92.9 GiB）。站 27 那两项 ＋4.0%、＋3.0% 是在另一个配置上一项一项单测的，几项之间互有重叠，不能相加来比。</p>''') + '''
''' + quiz("同事说：我的改动快了 3%，跑了两次 loss 都跟对照不一样，所以改动改了数值。你先问什么？",
           "一，对照自己跑两次一不一样（同一份程序几次逐位相同）；不一样就是竞争，先别比。二，第 0 步一不一样；一开始就不同，先查两边是不是同一份初始权重。三，两边都开强制舍入，离线逐处比被省掉的舍入；最后才是短跑比 loss。") + '''
  <p class="bridge">过了准入的刀才算数。主线到这里收住；接下来一条旁线：给公开 Hy4 带的稀疏注意力写一颗核，整模型换成同系列更小的 32 头配置，前面的规矩在一颗新核上再走一遍。</p>
</div></section>
'''

exec(compile(open(os.path.join(HERE, "topic08b_deck_dsa.py"), encoding="utf-8").read(), "topic08b_deck_dsa.py", "exec"))  # DSA 旁线（第十一、十二节）拆在这个文件里
exec(compile(open(os.path.join(HERE, "topic08b_deck_flash.py"), encoding="utf-8").read(), "topic08b_deck_flash.py", "exec"))  # 第十六节：换一个模型（Hy4 flash），12-06 补

exec(compile(open(os.path.join(HERE, "topic08b_deck_tail.py"), encoding="utf-8").read(), "topic08b_deck_tail.py", "exec"))  # 「拿回去用」与它的四张表拆在这个文件里


# ── 12-07 60 分钟版：节的顺序（主线七节在前，延伸阅读九节在后）──────────────
#   各节正文仍按原来的位置写在上面和三个子文件里，这里只负责排顺序、拼小节。
SEC_SCHED = SEC7_HEAD + PIECE_ST89 + PIECE_BARRIER + PIECE_MUON + PIECE_FUSED


def ext_fold(html, lead, summary):
    """整节折成延伸阅读：只留节标题、一句结论和一个折叠（照 80 分钟版第四、八节的样子）。"""
    k = html.index("</h2></div>") + len("</h2></div>")
    e = html.rindex("</div></section>")
    return (html[:k] + '\n  <p class="lead">结论：%s</p>\n  <details class="foldfig"><summary><b>%s（展开阅读）</b></summary>' % (lead, summary)
            + html[k:e] + "  </details>\n" + html[e:])


SEC_LINK = ext_fold(SEC_LINK, "主线 Hy4 上真卡在链路带宽上的，是每层专家权重的收集和梯度规约那一条（每设备约 186 GB/s，换几颗小核来跑都一样）；砍它靠少搬字节（梯度改 BF16 再加两条开关，−16.9%）和分队（−3.1%）；「一加一大于二」多半是口径。",
                    "里面有：链路速度、梯度改 BF16、一加一大于二、少搬不了就藏")
SEC_LONG = ext_fold(SEC_LONG, "换成长文，有效 MFU 从 11% 跳到 17.8%，步时反而慢 4.6%，原来的刀要重新排名；之后几站到定稿 4.116 秒（有效 24.18%），定稿后再抠三步到 3.9 秒；编译一格从 25 分钟压到 3 分钟。",
                    "里面有：刀重新排名、少重算一步、最后七站、核报耗时让括号变空、编译提速、梯度改回 FP32")
SEC_ADMIT = ext_fold(SEC_ADMIT, "不逐位的性能改动，凭什么还是同一个模型：先查同一份程序复跑一不一样（竞争），再查第 0 步是不是同一份初始权重，再两边开强制舍入逐处比、短跑比 loss；定稿后 300 步再整体验一遍。",
                     "里面有：竞争的开关 × 次数、初始化、强制舍入、定稿后 300 步")
SEC_DSA_3X = ext_fold(SEC_DSA_3X, "冲 3 倍先按车道摆账（主核下限 5.04 秒，只剩 60 毫秒）；小核上两刀；两个开关复跑分叉就先停下，查清是编译器里的竞争再接回；露出的账要记在最重的那颗上；256K 同作业 2.60 倍，再加三处小项约 2.64 倍。",
                      "里面有：预算、小核两刀、两个开关先停下、四成在等最慢那颗、链路上限、跨层预取、放大到 1024 片")
SEC_FLASH = ext_fold(SEC_FLASH, "同一套查法换到同族小一号的 Hy4 flash，一夜七刀从 4.76 秒压到 3.24 秒（有效 13.6% → 19.9%，随机权重，只看相对）；七刀里四刀照前面的规矩，三刀是新写的。",
                     "里面有：起点拆账、发搬运、逐键比配置、三维布局、滑窗、行数 × 行宽、数对不上先问三问、还差多少")
SEC_DSA_WHOLE = SEC_DSA_WHOLE.replace('</h2></div>', '</h2></div>\n  <p class="lead">结论：单层快了，整模型未必快：32K 注意力只占一小块，256K 才赚；索引器的蒸馏贵在重复；瓶颈会搬家，组合要在最终配置里重测。</p>', 1)
EXT_BANNER = '''
<div class="wrap" id="ext"><div class="extband"><b>延伸阅读</b>　第八到十六节 · 课上不讲 · 每节一句结论加一个折叠，想看经过再点开</div></div>
'''


BODY = (SEC_TIME + SEC_MEASURE + SEC_STRUCT + SEC_SCHED + SEC_BUSY + SEC_DSA + SEC_TAIL + EXT_BANNER
        + SEC_REF + SEC_LINK + SEC_COMPILER + SEC_LONG + SEC_ADMIT + SEC_DSA_WHOLE + SEC_DSA_ORDER + SEC_DSA_3X + SEC_FLASH)
BODY += '''
<section id="s-ledger"><div class="wrap">
  <details class="foldfig"><summary><b>遇到不认识的词，回这儿查</b>：MFU、步时、主核、小核、藏住、露出、关键路径、20 层底座……</summary>
  <ul>
    <li><b>步时</b>：训练里一次前向 ＋ 反向 ＋ 更新权重的墙钟时间。本讲取一格里稳定的几步的平均。</li>
    <li><b>MFU</b>：有用的计算 ÷（步时 × 峰值）。本讲的分子按模型真正需要的计算数（第二节），峰值按每设备 1155 TFLOP/s。</li>
    <li><b>设备</b>：软件看到的一个计算单元；v7x 一颗芯片是 2 个设备，各有一个主核。</li>
    <li><b>主核、小核</b>：TensorCore 和 SparseCore。主核做矩阵乘这些正活，小核跑集合通信和 token 搬运（专题二、七）。</li>
    <li><b>all-gather、reduce-scatter</b>：专题五讲过的两种集合通信：拼成全量；先求和、每人只留一份。</li>
    <li><b>藏住、露出</b>：通信期间主核在算别的 ＝ 藏住；主核停在完成点上等 ＝ 露出。</li>
    <li><b>关键路径</b>：从主核停下来等的那一刻往回追、一条接一条的依赖里最长的那条；它决定步时。</li>
    <li><b>20 层底座、半层底座</b>：只跑模型的一部分层、每层形状不变的测试配置。20 层底座留 78 层里的前 20 层；半层底座留 39 层主干、20 层视觉塔，加 MTP 头，每个设备的参数和每层的计算跟 128 片全量（78 层）一样。</li>
    <li><b>括号</b>：一条异步通信从调度器发起到主核走到它的完成点之间那一段；里面夹的计算越多越藏得住（1.3，第四节细讲）。</li>
    <li><b>层调度器、搭档</b>：编译器在主调度器之前给每条通信挑一颗计算当搭档，把通信的完成点钉在它旁边；候选是通信和报了耗时、单颗估计超过门槛的 Pallas 核（11.4）。</li>
    <li><b>trace、scan、fori_loop</b>：JAX 先在 Python 里把函数跑一遍、记下每个运算，叫 trace；Python 的 for 会被原样展开 N 份，<code>lax.scan</code>、<code>lax.fori_loop</code> 只记一份循环体（11.5）。</li>
    <li><b>耗时估计</b>：Pallas 手写的核通过公开接口 <code>pl.CostEstimate</code> 报给编译器的运算量、读写字节，调度器拿它换算这颗核要多久；不报的按几乎不花时间算（11.4）。</li>
    <li><b>Muon、正交化</b>：本讲模型用的优化器，每步先用几次矩阵乘把动量矩阵「正交化」，再加到 FP32 主权重上（第十一节）。</li>
    <li><b>逐位相同</b>：两个数的每一个二进制位都一样，不只是「看着相等」。</li>
    <li><b>DSA、索引器</b>：稀疏注意力：先用一个轻量的索引器给历史上每个 key 打分，每个 query 只挑分最高的 2048 个来算注意力（专题三；本讲第六节）。</li>
    <li><b>块稀疏</b>：注意力核按块（例如 512 × 512）算，整块没用才能跳过；挑选是一个个 token 散着挑时，块几乎都跳不掉（第六节）。</li>
    <li><b>拼单、并集、ρ、成员位</b>：相邻几个 query 拼一单，各自挑中的 key 合起来叫并集；并集行数 ÷ 2048 叫 ρ，越小越省；成员位记哪个 query 挑了并集里的哪一行（第六节）。</li>
    <li><b>账本</b>：第六节的说法，指稀疏核的元数据：每段收哪几行、谁挑了哪行、梯度加回哪里；只跟挑中的下标有关，开工前算一次。</li>
    <li><b>Pallas</b>：JAX 里手写 TPU kernel 的工具，地位近似 GPU 上的 Triton；主核、小核上的核都能用它写（11.4、第六节）。</li>
    <li><b>HLO</b>：XLA 的程序表示；优化后那份就是上卡跑的整步程序，「看产物」看的就是它（第十节、16.3）。</li>
    <li><b>custom-call</b>：手写的 Pallas 核在 HLO 里的样子，编译器把它当一个黑盒节点排（11.4）。</li>
    <li><b>XProf</b>：TPU 的 profile 工具，trace viewer 那一栏相当于 Nsight Systems 的时间线（第一节）。</li>
    <li><b>竞争</b>：两件事谁先做完没有定死，结果跟着先后变；表现为同一份程序跑出不同结果（第十二节）。</li>
    <li><b>强制舍入</b>：在正交化（牛顿迭代）里每一处转 BF16 之前套一层 reduce_precision（专题八 §5.4 的写法），编译器删不掉；比对时整体打开，生产不开（第十二节）。</li>
  </ul>
  </details>
</div></section>
'''

SHOTS = {}   # profile 截图（课程版，带红框），占位符 -> HTML；见 topic08b_shots.py
try:
    from topic08b_shots import SHOTS  # noqa: E402,F811
except ImportError:
    pass

FOOT = '''
<div class="wrap"><details class="foldfig"><summary><b>讲义怎么用</b>（授课稿；也可以整份丢给 AI 当助教）</summary>
''' + AIT.note("topic-09-lecture.html") + '''
</details></div>
<div class="wrap" style="padding:32px 0 64px">
  <p style="color:var(--gray)">
    ← 回 <a href="index.html">课程总纲</a>　·
    上一讲：<a href="topic-08.html">专题八 · GPU→TPU 训练精度对齐</a>　·
    <small>授课稿见<a href="topic-09-lecture.html">讲义</a>。数字都是实测；自己推出来的，标了「本课推导」。</small><br>
    本页由 <code>Courses/tools/topic08b-build.py</code> 生成 ——&nbsp;<b>正文写在那个脚本里</b>。</p>
</div>

</body></html>'''

FIGS = {
    "__FIG_WAITFORK__": ("fig-waitfork", "fig8b-waitfork.svg", "topic08b-fig-sixty.py",
        '<b>从上往下走一遍：先问小工闲不闲，再看三条路各做了什么。</b><br><em>三个例子在三个阶段量的，收益不能相加。</em>'),
    "__FIG_BUDGET__": ("fig-budget", "fig8b-budget.svg", "topic08b-fig-frame.py",
        '<b>上面绿条是理想，下面是实测：蓝是在算，红是在等。</b><br><em>一步的账取 profile 里的一步；绿条按每设备峰值算。</em>'),
    "__FIG_HIDE__": ("fig-hide", "fig8b-hide.svg", "topic08b-fig-frame.py",
        '<b>同一层里的三条通信：全藏住、藏一小半、露出一大半。</b><br><em>灰底多长不要紧，红多长才要紧。</em>'),
    "__FIG_LANES__": ("fig-lanes", "fig8b-lanes.svg", "topic08b-fig-frame.py",
        '<b>主核上每一段红，都在等小核上某一条通信做完。</b><br><em>只画 0.3 毫秒以上的事件。</em>'),
    "__FIG_DOCMASK__": ("fig-docmask", "fig8b-docmask.svg", "topic08b-fig-measure.py",
        '<b>左边是公式数的，右边是模型要的。</b><br><em>示意图的文档长度是编的；三个百分数分母不同，见出处。</em>'),
    "__FIG_NUMERATOR__": ("fig-numerator", "fig8b-numerator.svg", "topic08b-fig-measure.py",
        '<b>从上往下读：减掉两项，补上两项，剩下一半出头。</b><br><em>20 层底座上的一格；百分比都是占整个静态分子（608.55）的比例，所以跟上一张只算注意力的 8.4%–11.2% 不是一回事。</em>'),
    "__FIG_LADDER__": ("fig-ladder", "fig8b-ladder.svg", "topic08b-fig-ref.py",
        '<b>每一行只改一个条件，红条越长这一步越贵；红条首尾相接，接起来就是五项相乘。</b><br><em>专用实现＝上游只为 DeepSeek V3 手写的代码路径；通用实现＝本讲模型也走的那套。每一行前后两格都是实测；最后一行是推导。</em>'),
    "__FIG_SELFSLOW__": ("fig-selfslow", "fig8b-selfslow.svg", "topic08b-fig-ref.py",
        '<b>右边红的是自己多花的，左边绿的是省下的。</b><br><em>iHC：本讲模型每层同时传 4 条残差流、层间要混合，DeepSeek V3 没有这一步。最底下灰条是总差减出来的「其余」，没逐项拆：它只说明本讲模型在别处还省得更多，不改上面几项的读法。按最忙的设备修正以后的估计。</em>'),
    "__FIG_BUSIEST__": ("fig-busiest", "fig8b-busiest.svg", "topic08b-fig-ref.py",
        '<b>左边数活，右边算速度：活不一样多，耗时不能直接比。</b><br><em>两份 profile 都只录了设备 0。</em>'),
    "__FIG_HEAVYLIGHT__": ("fig-heavylight", "fig8b-heavylight.svg", "topic08b-fig-path.py",
        '<b>蓝的短了，红的长了：省下的大半变成了等。</b><br><em>两份 profile 不是同一步，只当量级。</em>'),
    "__FIG_MAXSUM__": ("fig-maxsum", "fig8b-maxsum.svg", "topic08b-fig-path.py",
        '<b>看第二、三行：以为一轮 6，其实 7。</b><br><em>示意小账，分钟数是编的。</em>'),
    "__FIG_COVER__": ("fig-cover", "fig8b-cover.svg", "topic08b-fig-path.py",
        '<b>橙条两组一样长；注意力一短，主核就停在橙条结束之前。</b><br><em>示意，不按比例。</em>'),
    "__FIG_FP32G__": ("fig-fp32g", "fig8b-fp32g.svg", "topic08b-fig-fp32g.py",
        '<b>左边一根比一根短，是在 FP32 上一步步救回来；右边同一个变换放到 BF16 上，反而变长。</b><br><em>每格同作业 24 步；最后一根对只改三处那格逐位相同。</em>'),
    "__FIG_LINKBW__": ("fig-linkbw", "fig8b-linkbw.svg", "topic08b-fig-chain.py",
        '<b>五个点一条线：耗时只跟字节走。</b><br><em>深青圈收集、紫点规约；有两对点几乎重叠。每设备速度＝每设备实收的字节 ÷ 单次耗时。</em>'),
    "__FIG_PERLAYER__": ("fig-perlayer", "fig8b-perlayer.svg", "topic08b-fig-chain.py",
        '<b>只看第三组：主核在等，29.5 → 8.5。</b><br><em>各层中位数。小核 0 忙时翻倍：梯度规约不再固定在小核 1，改由编译器分给两颗跑；变快靠的是字节减半，不是两颗一起跑。</em>'),
    "__FIG_ADDITIVE__": ("fig-additive", "fig8b-additive.svg", "topic08b-fig-chain.py",
        '<b>从①看到④，一次只变一样：①→② 只把加法换成乘法，几乎不动；②→③ 换成新数据，才跑到实测④的左边。</b><br><em>点越靠左越快；推的三行是本课推导。</em>'),
    "__FIG_TWOQUEUE__": ("fig-twoqueue", "fig8b-twoqueue.svg", "topic08b-fig-chain.py",
        '<b>左边一条队列塞满，右边两条队列各走各的。</b><br><em>排布是示意，忙时和步时是实测。</em>'),
    "__FIG_PHASES__": ("fig-phases", "fig8b-phases.svg", "topic08b-fig-sched.py",
        '<b>看最粗的那根：一步里最长的反向循环少了一成多。</b><br><em>细条是很短的段，百分比再大也只是一小截。profile 里的一步。</em>'),
    "__FIG_BARRIER__": ("fig-barrier", "fig8b-barrier.svg", "topic08b-fig-sched.py",
        '<b>左边那块紫条从横跨全程，缩回到优化器段；右边：括号里夹的计算多了，空括号几乎没了，小核的活没变。</b><br><em>左示意，右实测。</em>'),
    "__FIG_FUSED__": ("fig-fused", "fig8b-fused.svg", "topic08b-fig-sched.py",
        '<b>看红线之间夹了什么：上面夹着注意力反向，下面只剩融合核。</b><br><em>同一层、同一条通信；横向只排先后，不按时间比例，别拿两行的长短比快慢。</em>'),
    "__FIG_VMEM__": ("fig-vmem", "fig8b-vmem.svg", "topic08b-fig-tool.py",
        '<b>第一行是本想帮的注意力核：红的，慢了一点；绿的都在别处。</b><br><em>同一颗芯片、同一步前后相减。</em>'),
    "__FIG_FLIP__": ("fig-flip", "fig8b-flip.svg", "topic08b-fig-tool.py",
        '<b>每把刀看上下两行：短文和长文，方向或大小都变了。</b><br><em>长文那格只看方向。</em>'),
    "__FIG_BISECT__": ("fig-bisect", "fig8b-bisect.svg", "topic08b-fig-tool.py",
        '<b>红条是新版本，热循环每趟的指令包是旧版本的约五倍；最下面一行是代码里兜住以后。</b><br><em>「指令包」是编译器排好的一拍指令，条越长热循环越长。同一颗核单独离线编译。</em>'),
    "__FIG_MUON__": ("fig-muon", "fig8b-muon.svg", "topic08b-fig-long.py",
        '<b>上面三条箭头里两条是红的：FP32 主权重过去、又回来。下面只剩两条细的。</b><br><em>一块专家权重、一步、每设备；线越粗字节越多。</em>'),
    "__FIG_AGWIN__": ("fig-agwin", "fig8b-agwin.svg", "topic08b-fig-long.py",
        '<b>两条红线之间：上面夹着一长段蓝，下面几乎只剩红。</b><br><em>各层取中位；橙条长度示意。</em>'),
    "__FIG_CERATIO__": ("fig-ceratio", "fig8b-ceratio.svg", "topic08b-fig-cost.py",
        '<b>看点落在深色竖线哪一边、离多远：红的估长了，蓝的估短了。</b><br><em>每颗核单次；横轴对数刻度；融合核的实测取同形状的另一格。</em>'),
    "__FIG_CEBRACKET__": ("fig-cebracket", "fig8b-cebracket.svg", "topic08b-fig-cost.py",
        '<b>四行只差融合核头上那块牌子：报了，蓝条缩成一条缝；不报，蓝条回来。</b><br><em>左边是调度器自己的时间线（估计），右边是上卡实测。</em>'),
    "__FIG_CECELLS__": ("fig-cecells", "fig8b-cecells.svg", "topic08b-fig-cost.py",
        '<b>七根条里只有一根绿条：融合核不报耗时。</b><br><em>七格都叠在同一个对照上（连对照共八格），各跑在不同的常驻机器上。</em>'),
    "__FIG_CECELLS_B__": ("fig-cecells-b", "fig8b-cecells-b.svg", "topic08b-fig-cost.py",
        '<b>看第二行：空心圈挪到了对照实测线边上，实心点却往右跑。</b><br><em>「不报 ＋ 同样校准」那格没导出调度器估计。</em>'),
    "__FIG_CELAYER__": ("fig-celayer", "fig8b-celayer.svg", "topic08b-fig-cost.py",
        '<b>左右只差融合核在不在候选里：在，完成点钉在它旁边；不在，完成点回到矩阵乘旁边。</b><br><em>示意，省掉了次要规则；左右两行时间线的块长示意。</em>'),
    "__FIG_CETHRESH__": ("fig-cethresh", "fig8b-cethresh.svg", "topic08b-fig-cost.py",
        '<b>看最低点在 3 ms；左边默认最差，右边灰框里谁都不够格。</b><br><em>客观判据的整步预测，只用来排名；3 ms 那格上卡只快 1.0%，见正文。</em>'),
    "__FIG_AOT__": ("fig-aot", "fig8b-aot.svg", "topic08b-fig-aot.py",
        '<b>看最后一行：两根条一样长，128 片和半层编得一样快。</b><br><em>独占一台编译机；每行叠在上一行之上。图上是在定稿代码上逐刀量的，最后一行三刀全开（半层 154、128 片 153 秒），第一刀上卡变慢没采用；采用的两刀在推荐配置的代码上量，半层 183、128 片 181 秒（同一份代码三刀全开是 154／166 秒）。</em>'),
    "__FIG_A2A__": ("fig-a2a", "fig8b-a2a.svg", "topic08b-fig-tool.py",
        '<b>看紫块在哪条车道：第二行跑到了主核上。</b><br><em>块的位置和长短是示意；右边的代价是实测。</em>'),
    "__FIG_INIT__": ("fig-init", "fig8b-init.svg", "topic08b-fig-admit.py",
        '<b>左边两种切法拼出来的方块不一样，右边一样。</b><br><em>方块是示意；loss 是实测。</em>'),
    "__FIG_RACE__": ("fig-race", "fig8b-race.svg", "topic08b-fig-admit.py",
        '<b>Ⓐ 是更早的一份坏程序，一格只加一个开关：看哪一格从红变绿；Ⓑ 看每一行有没有混色：混了，这一格就出过两种结果。</b><br><em>每个圆点跑一次；「两个 all-to-all 开关」就是把优化器那批 all-to-all 交给小核的那两个（第四节）。复跑逐位这条规矩，TPU 上只在单切片实测成立，没有官方书面保证，交给小核的集合通信也没验过；第十五节有一例编译器里的反例，自写核那一例在延伸阅读第十四节；GPU 上用原子加的核默认就不逐位。</em>'),
    "__FIG_CURVE__": ("fig-curve", "fig8b-curve.svg", "topic08b-fig-curve.py",
        '<b>前两刀最大：改专家并行 −45%、搬来注意力配置 −29%；之后每站几个百分点，最右端「之后」三步，后两步落到 25% 线以下。</b>'),
    "__FIG_MILE__": ("fig-mile", "fig8b-mile.svg", "topic08b-fig-curve.py",
        '<b>看黑条和最下面那根灰条：同一个底座上量的，能直接相除。</b><br><em>每根灰条后面的倍数是对上一根。</em>'),
    "__FIG_CHRON__": ("fig-chron", "fig8b-chron.svg", "topic08b-fig-chron.py",
        '<b>三块各看各的：每块从左往右一站一站变矮。</b><br><em>块与块之间换过底座或数据，同一配置量了两次。</em>'),
    "__FIG_FRONT__": ("fig-front", "fig8b-front.svg", "topic08b-fig-chron.py",
        '<b>先看颜色：灰虚框＝原样起点，深青＝砍通信字节（站 1），蓝＝排法与 kernel，橙＝给小核队列减负，灰＝数据；越往下一刀越小。</b><br><em>每一站叠在上一站之上。</em>'),
    "__FIG_DSAMOE__": ("fig-dsa-moe", "fig8b-dsa-moe.svg", "topic08b-fig-dsa.py",
        '<b>左边四块全是红框：块里有一个蓝格，整块就得算。右边只剩 8 列，全是这一单要的 key。</b><br><em>玩具账，挑选是编的；真实的重叠程度在出处里。</em>'),
    "__FIG_DSAPERROW__": ("fig-dsa-perrow", "fig8b-dsa-perrow.svg", "topic08b-fig-dsa.py",
        '<b>上面比每行两根条：MoE 那行紫条藏在蓝条底下；DSA 那行蓝条不到 2 纳秒，紫条 13–16 纳秒，红框里那截露在外面。下面看段数越多越短。</b><br><em>算一行按峰值，是本课推导；搬一行和下半是实测。</em>'),
    "__FIG_DSAARCH__": ("fig-dsa-arch", "fig8b-dsa-arch.svg", "topic08b-fig-dsa.py",
        '<b>上面看框的颜色：蓝的在主核上跑，紫的在小核上跑，灰的是编译器生成的；①② 里那个小框是不在主核上的那一半。下面看紫块和蓝块错开一格。</b><br><em>时间线是示意。</em>'),
    "__FIG_DSALADDER__": ("fig-dsa-ladder", "fig8b-dsa-ladder.svg", "topic08b-fig-dsa.py",
        '<b>每一段从上往下看：条越来越短，跨过虚线就标「✓ 快」。</b><br><em>三段口径不同，只在段内跟各自的稠密比；最下面是账本，单独一条线。</em>'),
    "__FIG_DSARESULT__": ("fig-dsa-result", "fig8b-dsa-result.svg", "topic08b-fig-dsa.py",
        '<b>左右两块比例尺不同：32K 绿条比灰条短一截，256K 短到五分之一以下。</b><br><em>浅绿那一小截是摊进每层的账本（推断）。</em>'),
    "__FIG_DSALAYER__": ("fig-dsa-layer", "fig8b-dsa-layer.svg", "topic08b-fig-dsa.py",
        '<b>看每组下面那根实条比上面的相加短了多少：稠密短 14.9，稀疏一点没短，红的等通信长了。</b><br><em>整层代理，不是真实的层。</em>'),
    "__FIG_DSAQB__": ("fig-dsa-qb", "fig8b-dsa-qb.svg", "topic08b-fig-dsa.py",
        '<b>每档看两根柱里高的那根：32 头在一单 32 个最矮，64 头在一单 16 个最矮。</b><br><em>两种模型都是一单 1024 行。</em>'),
    "__FIG_DSASTEP__": ("fig-dsa-step", "fig8b-dsa-step.svg", "topic08b-fig-dsa.py",
        '<b>先比灰色那段：32K 本来就短，256K 占了大半；稀疏把它砍掉以后，紫色的新增开销在 32K 上比省下的还多。</b><br><em>条长是 profile 中位步，倍数用日志步时；同一种切法放大，每设备 token 数相同；挑选是合成的。</em>'),
    "__FIG_DSASHARE__": ("fig-dsa-share", "fig8b-dsa-share.svg", "topic08b-fig-dsa.py",
        '<b>右图看灰线和橙线在哪交叉：约 17K 以后注意力就是大头。绿线几乎是平的；256K 时红线（indexer，约 195）还高过绿线（约 115）：只有稠密注意力的 2.6%，却比稀疏注意力本身还多。</b><br><em>纵轴按对数画；本课推导，锚点是左边两根实测分子。</em>'),
    "__FIG_DSAMFU__": ("fig-dsa-mfu", "fig8b-dsa-mfu.svg", "topic08b-fig-dsa.py",
        '<b>同一步、同一个分母，三根条差十倍，差的全在分子怎么数。</b><br><em>下面那几根红条：indexer 的量一层一层打折。</em>'),
    "__FIG_DSAAUX__": ("fig-dsa-aux", "fig8b-dsa-aux.svg", "topic08b-fig-dsa.py",
        '<b>上面数蓝格：35 层只有 11 层自己挑；下面看第三根里紫的那段：热身（先只训 indexer 的阶段）的教师占 84%。</b><br><em>整模型实测，256K，合成挑选。</em>'),
    "__FIG_DSALEN__": ("fig-dsa-len", "fig8b-dsa-len.svg", "topic08b-fig-dsa.py",
        '<b>右图看深蓝线：64K 起穿过虚线，256K 到 2.18；浅蓝是前一版。</b><br><em>深蓝是真实挑选回放，浅蓝是合成挑选。</em>'),
    "__FIG_DSAKD__": ("fig-dsa-kd", "fig8b-dsa-kd.svg", "topic08b-fig-dsa.py",
        '<b>看红色虚框那三刀：都是去掉重复计算。</b><br><em>阶段按组合顺序，单项收益不能直接相加。</em>'),
    "__FIG_DSATEACHER__": ("fig-dsa-teacher", "fig8b-dsa-teacher.svg", "topic08b-fig-dsa.py",
        '<b>比两条时间线上的紫块：上面是整整一遍，下面只是每段末尾一小截。</b><br><em>示意，块长不按比例；数字是 256K 整模型实测。</em>'),
    "__FIG_DSASCQ__": ("fig-dsa-scq", "fig8b-dsa-scq.svg", "topic08b-fig-dsa.py",
        '<b>比上面两组：主核的蓝块变短了，小核上的橙块却收尾得比它晚，红色出来了。</b><br><em>示意；只有慢 0.15 秒、慢 2.2 秒两个数是实测。</em>'),
    "__FIG_DSACAP__": ("fig-dsa-cap", "fig8b-dsa-cap.svg", "topic08b-fig-dsa.py",
        '<b>看 256K 那根蓝条：越过红线（旧容量），没越过绿线（新容量）。下面比两条时间线：不开回放丢段，开回放整步重跑。</b><br><em>段数来自真实挑选回放；下面是示意。</em>'),
    "__FIG_DSA64K__": ("fig-dsa-64k", "fig8b-dsa-64k.svg", "topic08b-fig-dsa.py",
        '<b>上面：注意力全省掉也只到约 2 倍；下面：只量注意力，离 2 倍的虚框还差一截。</b><br><em>64K 整模型与单层算子组两种口径。</em>'),
    "__FIG_DSA3X__": ("fig-dsa-3x", "fig8b-dsa-3x.svg", "topic08b-fig-dsa.py",
        '<b>上面看灰段后面剩多少：3 倍只给 1.7 秒，现在用了 3.6；下面看红段：等待全去掉，蓝段还长过绿线。</b><br><em>256K 整模型；前向是同作业 profile 的一步。</em>'),
    "__FIG_DSAKVQ__": ("fig-dsa-kvq", "fig8b-dsa-kvq.svg", "topic08b-fig-dsa.py",
        '<b>两根条差 32 倍：key 只有 128 维、所有头共用，query 有 32 个头。</b><br><em>每设备的字节，本课推导。</em>'),
    "__FIG_DSAABLATE__": ("fig-dsa-ablate", "fig8b-dsa-ablate.svg", "topic08b-fig-dsa.py",
        '<b>绿的两根很短，红的七根都往右：变慢的那几刀，右边写的去处大多是小核上的等待。</b><br><em>256K 整模型、真实挑选、同作业。</em>'),
    "__FIG_DSAUNI__": ("fig-dsa-uni", "fig8b-dsa-uni.svg", "topic08b-fig-dsa2.py",
        '<b>左图看绿线：每个长度都比深蓝那一版高一截，256K 到 2.35；右图最后一格是换到现行代码以后的读数。</b><br><em>每格同作业对稠密、真实挑选回放。</em>'),
    "__FIG_DSAORDER__": ("fig-dsa-order", "fig8b-dsa-order.svg", "topic08b-fig-dsa2.py",
        '<b>比三行紫块：屏障那行八块挤在最前，空内核那行每块等前面第四块的核，轮转那行只隔两块。</b><br><em>示意；右边的数是最终编译产物里核出来的。</em>'),
    "__FIG_FEQ__": ("fig-feq", "fig8b-feq.svg", "topic08b-fig-dsa2.py",
        '<b>左边看下面那组：差 1 个 ulp，梯度一点不给；中间看橙色那一行：比的是重算出来的那份。</b><br><em>通用例子，跟哪个模型无关；左边的数是纯 JAX 在 CPU 上跑的。</em>'),
    "__FIG_DSAFENCE__": ("fig-dsa-fence", "fig8b-dsa-fence.svg", "topic08b-fig-dsa2.py",
        '<b>看虚线：wait 在读完时就返回了，深蓝的写还没落地；下面那行多了一小段绿的，后面的才排在写落地之后。</b><br><em>示意，块长不按比例。</em>'),
    "__FIG_DSAFLAT__": ("fig-dsa-flat", "fig8b-dsa-flat.svg", "topic08b-fig-dsa2.py",
        '<b>比中间那行：四个橙块挤在最前，紫色的收集一起发、红色在等；最下面那行又变回一层一层。</b><br><em>示意；右边的读数是 256K 同作业实测。</em>'),
    "__FIG_DSAPOT__": ("fig-dsa-pot", "fig8b-dsa-pot.svg", "topic08b-fig-dsa2.py",
        '<b>比每行深灰和浅蓝：深灰是现在盖住的，浅蓝是能盖的；只有最后一行浅蓝也很短。右边的分段条是要插队越过的小核活。</b><br><em>256K，同作业 profile。</em>'),
    "__FIG_DSABUDGET__": ("fig-dsa-budget", "fig8b-dsa-budget.svg", "topic08b-fig-dsa2.py",
        '<b>看绿虚线：主核计算那根已经贴着它；最下面虚框那根已经越过它。</b><br><em>256K，profile 中位步，毫秒。</em>'),
    "__FIG_DSASLOTS__": ("fig-dsa-slots", "fig8b-dsa-slots.svg", "topic08b-fig-dsa2.py",
        '<b>左边比蓝条和灰条：现在只用到峰值的一半多；中间红色最长：加载在等；右边下面那行，橙块挤在一起，紫块连上了。</b><br><em>单卡单测；流水是示意。</em>'),
    "__FIG_DSASHIFT__": ("fig-dsa-shift", "fig8b-dsa-shift.svg", "topic08b-fig-dsa2.py",
        '<b>从上往下看条一截截变短：两核合计 756，最后只有 200 落到一步上。</b><br><em>256K，同作业 profile；20 毫秒那一行是推断。</em>'),
    "__FIG_DSAROT__": ("fig-dsa-rot", "fig8b-dsa-rot.svg", "topic08b-fig-dsa2.py",
        '<b>左边比两个格子：原来一列一个颜色，错开以后斜着走；右边看灰条四根一样长，绿条跟着可见比例变短。</b><br><em>左边是示意，右边是单卡单测。</em>'),
    "__FIG_RULER__": ("fig-ruler", "fig8b-ruler.svg", "topic08b-fig-measure.py",
        '<b>蓝点挤成一团，红点远在带外。</b><br><em>上一行同一个作业，下一行不同作业。这是这台 TPU、这个作业里量的尺子，换硬件要自己量。</em>'),
}
FIGS.update(FIGS_DSA_EXTRA)   # 第六节起新增的图登记在 topic08b_deck_dsa.py

# ── 讲义照稿地板：从讲义成品里读（讲义构建会反过来断言封面 ＝ 地板）──
_LEC = os.path.join(OUT_DIR, "topic-09-lecture.html")
_floor = None
if os.path.exists(_LEC):
    _m = re.search(r"<b>(\d+)′</b></td><td><b>\d+′</b></td></tr></tbody></table>", io.open(_LEC, encoding="utf-8").read())
    _floor = _m and int(_m.group(1))
FLOOR_MIN = str(_floor or 0)


def _numsub(s):
    return re.sub(r"«([A-Z0-9_]+)»", lambda m: FLOOR_MIN if m.group(1) == "FLOOR_MIN" else N.show(getattr(N, m.group(1))), s)


_html = _numsub(head + HERO + FOUND + DATA_TABLE + BODY + FOOT)
for _sh in re.findall(r"__SHOT_[A-Z0-9]+__", _html):
    _html = _html.replace(_sh, SHOTS.get(_sh, ""))
# ── 动画（Manim，手册第 10 篇；照专题八 topic08-build.py 的嵌法）：静态图在上，动画排在对应静态图下面 ──
#   步点写在 manim/steps/<Scene>.json，挂到 <video data-pauses>；图注秒数从同一份 json 取。
import json  # noqa: E402
from topic06_common import STEP_JS as _STEP_JS, REDUCED_MOTION_JS as _RM_JS  # noqa: E402
ANIMS = {}   # 占位符 -> (anim id, mp4, Scene, 图注一句, 图注补充, aria-label)
try:
    from topic08b_anims import ANIMS  # noqa: E402,F811   动画登记表单独放一个文件，正文脚本不再变长
except ImportError:
    pass


def _anim_html(aid, mp4, scene, cap, sub, aria, first=False):
    _sp = os.path.join(HERE, "manim", "steps", scene + ".json")
    assert os.path.exists(os.path.join(OUT_DIR, "media", mp4)), "缺动画 %s" % mp4
    st = json.load(io.open(_sp, encoding="utf-8")) if os.path.exists(_sp) else {"pauses": [], "duration": None}
    if st["duration"] is None:
        import subprocess
        st["duration"] = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                                       "csv=p=0", os.path.join(OUT_DIR, "media", mp4)]).decode().strip())
    pauses = ",".join("%.2f" % t for t in st["pauses"])
    return ('<figure class="fbox fwide" id="%s">\n<video src="media/%s" autoplay loop muted playsinline%s\n'
            '       aria-label="%s"></video>\n<figcaption><b>%s</b></figcaption>\n'
            '  <details class="figsrc"><summary>出处与口径</summary><p>%d 秒，Manim 渲染%s%s</p></details></figure>'
            % (aid, mp4, (' data-pauses="%s"' % pauses) if pauses else "", aria.replace('"', "&quot;").replace("§", "&#167;"), cap, round(st["duration"]),
               ("；默认连续播放；取消勾选「连续播放」、点「⟲ 重来」，再点「开始」一步一步看。" if first else "，可一步一步看。") if pauses else "。", sub))


for _ph in sorted(set(re.findall(r"__ANIM_[A-Z0-9]+__", _html)) - set(ANIMS)):
    print("   ⚠️  动画占位符 %s 还没登记（片子未交付），先留空" % _ph)
    _html = _html.replace(_ph, "")
if ANIMS:
    _first_anim = min(ANIMS, key=_html.find)
    for _ph, _a in ANIMS.items():
        assert _html.count(_ph) == 1, "%s 在正文里出现 %d 次" % (_ph, _html.count(_ph))
        _html = _html.replace(_ph, _anim_html(*[_numsub(_x) for _x in _a], first=(_ph == _first_anim)))
    _html = _html.replace("</body>", _STEP_JS + _RM_JS + "</body>")
assert _html.count("<!--") == _html.count("-->"), "HTML 注释没闭合"
_html = P.place_figs(_html, {_k: _v[:3] + (_numsub(_v[3]),) for _k, _v in FIGS.items()})
assert "«" not in _html and "»" not in _html, "还有 «名字» 占位符没落地"
_leak = sorted(set(re.findall(r"__[A-Z][A-Z_0-9]*__", _html)))
assert not _leak, "占位符没落地：%s" % "、".join(_leak)
for _tag in ("h2", "h3", "section", "div", "details", "table"):
    _o = len(re.findall(r"<%s[ >]" % _tag, _html))
    _c = _html.count("</%s>" % _tag)
    assert _o == _c, "<%s> 开 %d 个、闭 %d 个" % (_tag, _o, _c)

# ⭐ 正文里手打的关键数，必须在对应的图里也出现（图是脚本现算的）
_NUM_LOCK = [("0.58", "fig8b-budget.svg"), ("3.18", "fig8b-budget.svg"), ("2.07", "fig8b-budget.svg"),
             ("16.2", "fig8b-lanes.svg"), ("10.1", "fig8b-lanes.svg"), ("6.1", "fig8b-hide.svg"), ("27.7", "fig8b-lanes.svg"), ("325.18", "fig8b-numerator.svg"),
             ("0.002", "fig8b-ruler.svg"), ("0.018", "fig8b-ruler.svg"), ("72", "fig8b-ruler.svg"), ("1.7", "fig8b-busiest.svg"), ("66", "fig8b-busiest.svg"), ("541", "fig8b-heavylight.svg"), ("672", "fig8b-heavylight.svg"), ("186", "fig8b-linkbw.svg"), ("8.5", "fig8b-perlayer.svg"), ("4.413", "fig8b-additive.svg"), ("4.280", "fig8b-twoqueue.svg"), ("1261", "fig8b-barrier.svg"), ("801", "fig8b-barrier.svg"), ("183", "fig8b-fused.svg"), ("202", "fig8b-bisect.svg"),
             ("4.377", "fig8b-muon.svg"), ("5 份", "fig8b-muon.svg"), ("4.351", "fig8b-agwin.svg"),
             ("290.5", "fig8b-cebracket.svg"), ("11.9", "fig8b-cebracket.svg"), ("0.48", "fig8b-cebracket.svg"), ("3965", "fig8b-cecells-b.svg"), ("3.931", "fig8b-cecells.svg"),
             ("11.9", "fig8b-celayer.svg"), ("1522", "fig8b-aot.svg"), ("153", "fig8b-aot.svg"), ("361", "fig8b-aot.svg"),
             ("43.4", "fig8b-dsa-ladder.svg"), ("12.5", "fig8b-dsa-ladder.svg"), ("8.8", "fig8b-dsa-perrow.svg"), ("1.9 纳秒", "fig8b-dsa-perrow.svg"),
             ("3800 万", "fig8b-dsa-perrow.svg"), ("111 万", "fig8b-dsa-perrow.svg"), ("1.29", "fig8b-dsa-result.svg"), ("1.61", "fig8b-dsa-result.svg"),
             ("14.9", "fig8b-dsa-layer.svg"), ("14.3", "fig8b-dsa-layer.svg"), ("0.85", "fig8b-dsa-arch.svg"),
             ("2.18", "fig8b-dsa-len.svg"), ("5.11", "fig8b-dsa-3x.svg"), ("1.94", "fig8b-dsa-3x.svg"), ("1.71", "fig8b-dsa-ablate.svg"),
             ("2.35", "fig8b-dsa-uni.svg"), ("3732", "fig8b-dsa-fence.svg"), ("0.83", "fig8b-dsa-flat.svg"), ("0.53", "fig8b-dsa-flat.svg"),
             ("5044", "fig8b-dsa-budget.svg"), ("3.4 毫秒", "fig8b-dsa-pot.svg"), ("1.34", "fig8b-dsa-slots.svg"), ("57%", "fig8b-dsa-slots.svg"), ("756", "fig8b-dsa-shift.svg"), ("1.69", "fig8b-dsa-rot.svg")]
for _n, _svg in _NUM_LOCK:
    _g = io.open(os.path.join(HERE, _svg), encoding="utf-8").read()
    assert _n in _g, "%s 里没有 %s —— 图脚本改了，正文没跟上" % (_svg, _n)
    assert _n in _html.split("<svg")[0] + re.sub(r"<svg.*?</svg>", "", _html, flags=re.S), "正文里已经没有 %s 了" % _n

# ── 公开仓库闸门兜底：源码与产物里不许出现内部名字。禁词表在仓库外的私有文件里（见 course_banned.py），
#    公开源码里连哈希都不放 —— 短词的哈希能被反推（2026-11-28 改）。──
import course_banned  # noqa: E402

_SRC = "\n".join(io.open(_f, encoding="utf-8").read() for _f in sorted(glob.glob(os.path.join(HERE, "topic08b*")) + glob.glob(os.path.join(HERE, "manim", "topic08b*"))))
_MC_URL = "https://huggingface.co/tencent/Hy4"   # 只为公开模型卡链接放行（11-22 定：可点名公开的 Hy4）
_hits = course_banned.find("topic08b", _SRC.replace(_MC_URL, ""), _html.replace(_MC_URL, ""))   # None ＝ CI 里跳过（它自己会打提示）
assert not _hits, "源码或产物里出现了禁词（%d 处）%s" % (len(_hits), os.environ.get("T8B_SHOWBAN") and _hits or "")
# 写稿时段的时间词不许出现；切片规模只许写我们自己测过的规模（不推测生产规模）。客户相关词由上面的禁词表拦。（11-22 改）
_LAYER_PATS = [r"(?<![\d.])\d+\s*片(?!上)", "\u4eca\u665a", "\u5f53\u665a", "\u901a\u5bb5", "\u591c\u91cc", "\u51cc\u6668", "\u6628\u665a", "\u540c\u665a"]   # 11-29 加后六个时间词
_lay = [(p, m.group(0)) for p in _LAYER_PATS for m in re.finditer(p, re.sub(r"<svg.*?</svg>", "", _SRC + _html, flags=re.S) + "".join(re.findall(r"<text[^>]*>[^<]*</text>", _html)))]
_lay = [x for x in _lay if re.sub(r"\s", "", x[1]) not in ("64片", "128片", "256片", "512片", "1024片")]   # 256／512／1024 片是第十五节实测过的放大读数（11-29 加）
assert not _lay, "出现了没测过的切片规模／写稿那晚的说法：%s" % _lay[:8]

_html = P.add_figonly_toggle(_html)
# 照专题八：课件默认折叠（投屏用），只在这一页改
_a = 'set(saved === null ? false : saved === "1");'
_b = 'var KEY = "figonly:" + location.pathname.split("/").pop();'
assert _html.count(_a) == 1 and _html.count(_b) == 1, "折叠开关的 JS 变了，默认折叠没装上"
_html = _html.replace(_a, 'set(saved === null ? true : saved === "1");').replace(_b, 'var KEY = "figonly-v2:" + location.pathname.split("/").pop();')
# 折叠渲染检查（HTML 版）：summary 里不放链接；折叠不能是空的
for _m in re.finditer(r"<summary>(.*?)</summary>(.*?)</details>", _html, flags=re.S):
    assert "<a " not in _m.group(1), "折叠标题里不放链接：%s" % _m.group(1)[:60]
    assert re.sub(r"<[^>]+>|\s", "", _m.group(2)) or "<svg" in _m.group(2) or "<img" in _m.group(2), "空折叠：%s" % _m.group(1)[:60]
# 目录从成品里现取（12-07：节的顺序改了以后不再手抄一份 SECTIONS）
SECTIONS = [(m.group(1), m.group(2), re.sub(r"<[^>]+>", "", m.group(3)))
            for m in re.finditer(r'<section id="(s[一二三四五六七八九十]+)"><div class="wrap"><div class="stn"><span class="badge">第 ([一二三四五六七八九十]+) 节</span><h2>(.*?)</h2>', _html)]
assert [x[1] for x in SECTIONS] == [_cn(i) for i in range(1, len(SECTIONS) + 1)], "节号没按顺序排：%s" % [x[1] for x in SECTIONS]
P.finish(_html, OUT, SECTIONS, "topic-09.html")
# 吸顶目录只留主线七节 ＋ 一个「延伸阅读」入口（16 个条目一排放不下，版面体检报右撑；12-07）
_out = io.open(OUT, encoding="utf-8").read()
_m = re.search(r'(<nav class="tocbar" id="tocbar"><div class="tocbar-in"><span class="tocbar-lb">目录</span>)(.*?)(</div></nav>)', _out, re.S)
assert _m, "吸顶目录没找到"
_items = re.findall(r'<a href="#s[^"]+".*?</a>', _m.group(2))
assert len(_items) == 16, len(_items)
_out = _out[:_m.start(2)] + "".join(_items[:7]) + '<a href="#ext" title="第八到十六节 · 延伸阅读">延伸阅读</a>' + _out[_m.end(2):]
io.open(OUT, "w", encoding="utf-8").write(_out)
