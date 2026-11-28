"""公开仓库闸门的禁词兜底：禁词表在仓库外的私有文件里，这里只放读表和比对的代码。

⛔ 本仓库是公开的。禁词表**一个字、一个哈希都不许写进来** ——
   以前专题八、九把禁词存成「sha256 前 12 位＋长度」，以为这样算藏住了；
   可短词的取值空间很小，拿几十个猜测词或者一份内部笔记做滑窗，几秒就全反推出来了。
   哈希只防手滑，不防看的人。（2026-11-28 改成读私有文件，git 历史没改写。）

表在哪：
    默认 ~/my-private/courses-internal/banned-terms.txt（私有仓库 my-private）
    环境变量 COURSES_BANNED_TERMS 可以指到别处
    格式见那份文件的开头：[节名] 分节，一行一个词，按子串、区分大小写匹配；
    `sha256:<前12位>:<长度>` 是给反推不出原词的旧条目留的兼容写法。

找不到表时：
    本机：直接退出并说去哪里配 —— 闸门不能因为少一个文件就悄悄变成摆设
    CI（环境变量 CI 非空）：跳过这一项，打一行醒目的提示，**调用方拿到 None，
    要自己当成「没检查」而不是「通过」**

用法（构建脚本里）：
    import course_banned
    _hits = course_banned.find("topic08", text)    # None ＝ 跳过；空集合 ＝ 通过
    if _hits is not None:
        assert not _hits, "出现了禁词（%d 处）" % len(_hits)

⭐ 报错时默认只报处数、不复述命中的词（构建日志会被贴进提交说明和公开评审）；
   要看是哪几个词，本机设调用方约定的 *_SHOWBAN 环境变量。
"""
import hashlib
import os
import sys

ENV = "COURSES_BANNED_TERMS"
DEFAULT = os.path.expanduser("~/my-private/courses-internal/banned-terms.txt")

_CACHE = {}


def path():
    return os.environ.get(ENV) or DEFAULT


def load(section):
    """返回 (词集合, {长度: 哈希前缀集合})；CI 下找不到表返回 None。"""
    p = path()
    if not os.path.isfile(p):
        if os.environ.get("CI"):
            sys.stderr.write("⚠️⚠️ [禁词闸门] 跳过「%s」：CI 里没有私有禁词表（%s）。"
                             "这一项没有检查 —— 不是通过。\n" % (section, p))
            return None
        sys.exit("❌ [禁词闸门] 读不到私有禁词表：%s\n"
                 "   本机构建必须有它：拉取私有仓库 my-private（文件在 courses-internal/banned-terms.txt），\n"
                 "   或者用环境变量 %s 指向它所在的路径。" % (p, ENV))
    if p not in _CACHE:
        secs, cur = {}, None
        with open(p, encoding="utf-8") as fh:
            for ln, raw in enumerate(fh, 1):
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("[") and s.endswith("]"):
                    cur = secs.setdefault(s[1:-1].strip(), (set(), {}))
                    continue
                if cur is None:
                    sys.exit("❌ [禁词闸门] %s 第 %d 行在任何 [节名] 之前" % (p, ln))
                if s.startswith("sha256:"):
                    _tag, h, n = s.split(":")
                    assert len(h) == 12 and int(n) > 0, "%s 第 %d 行兼容项格式不对" % (p, ln)
                    cur[1].setdefault(int(n), set()).add(h)
                else:
                    cur[0].add(s)
        _CACHE[p] = secs
    secs = _CACHE[p]
    if section not in secs or not (secs[section][0] or secs[section][1]):
        sys.exit("❌ [禁词闸门] 私有禁词表 %s 里没有「[%s]」这一节（或者是空的）" % (p, section))
    return secs[section]


def find(section, *texts):
    """返回命中的词组成的集合；CI 下跳过时返回 None（调用方不得当成通过）。"""
    tab = load(section)
    if tab is None:
        return None
    words, hashed = tab
    hits = set()
    for t in texts:
        hits |= {w for w in words if w in t}
        for n, want in hashed.items():
            for k in range(len(t) - n + 1):
                if hashlib.sha256(t[k:k + n].encode("utf-8")).hexdigest()[:12] in want:
                    hits.add(t[k:k + n])
    return hits
