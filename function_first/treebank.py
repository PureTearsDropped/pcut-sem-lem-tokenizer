#!/usr/bin/env python3
"""treebank.py — CoNLL-U（UniDic 品詞つき、文節の印 BunsetuBILabel つき）を読む。場所は呼ぶ側が渡す。"""
FUNC = ("助詞", "助動詞")
def is_func(xpos): return xpos.split("-")[0] in FUNC
def is_verb_type(xpos): return xpos.startswith(("助動詞", "助詞-接続助詞", "助詞-終助詞"))

def read(path, limit=None):
    """-> [(text, [(start, end, xpos)], [phrase_start, …])]"""
    out = []; cur = []
    def flush():
        if not cur: return
        text = ""; toks = []; starts = []
        for form, xpos, isB in cur:
            a = len(text); text += form; toks.append((a, len(text), xpos))
            if isB or not starts: starts.append(a)
        out.append((text, toks, starts)); cur.clear()
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if not ln:
            flush()
            if limit and len(out) >= limit: break
        elif not ln.startswith("#"):
            f = ln.split("\t")
            if f[0].isdigit(): cur.append((f[1], f[4], "BunsetuBILabel=B" in f[9]))
    flush(); return out
