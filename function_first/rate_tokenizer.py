#!/usr/bin/env python3
"""rate_tokenizer.py — 機能語を先に置くトークナイザ（試作）/ function-words-first tokenizer (experimental).

辞書 3 つと規則 2 つだけで切る。カッターの信号は使わない。
  機能語の辞書   : つなげた機能語（には・ました・のか …）と出現率
  ひらがなの辞書 : ひらがなだけで書く内容語（いる・こと・もの …）と出現率
  内容語の辞書   : 生の文章から数えた「それだけで 1 つのかたまりとして出た回数」
                   （見たことのないかたまりは、長いほど出にくいとする）
  規則 1         : 機能語は隣り合わない（続くなら、つなげた 1 つの機能語）
  規則 2         : 述語は、付いている機能語ごと 1 つの単位にする（to_units）

借りた表は data/ の TSV（build_tables.py が作る）。数えた辞書は build_model.py が作るフォルダ。コーパスの場所はコードに書かない。
"""
import json, math, os, re, unicodedata

def _name(ch): return unicodedata.name(ch, "")
def is_hiragana(ch): return "HIRAGANA" in _name(ch)
def is_kanji(ch): return "CJK UNIFIED" in _name(ch)
def is_punct(ch):
    n = _name(ch)
    return not ("HIRAGANA" in n or "KATAKANA" in n or "CJK UNIFIED" in n or "DIGIT" in n or "LATIN" in n or ch in "々〆ヶー")
def is_attach_only(ch):
    """小書きの仮名・長音・踊り字: その直前では切らない"""
    n = _name(ch)
    return ("SMALL" in n and ("HIRAGANA" in n or "KATAKANA" in n)) or "PROLONGED SOUND" in n or "ITERATION MARK" in n

CASE_CHARS = "はがをにへでともの"
CASE_PARTICLES = {"は", "が", "を", "に", "へ", "で", "と", "の", "も", "から", "まで", "より"}

def read_tsv(path):
    """# で始まる行は注釈。-> [[欄, …]]"""
    return [ln.rstrip("\n").split("\t") for ln in open(path, encoding="utf-8") if ln.strip() and not ln.startswith("#")]

def load_tables(tables):
    """借りた表（data/ の 3 つの TSV）を読む -> FD, FE, KV, HD"""
    FD = {}; FE = {}
    for w, k, cuts in read_tsv(os.path.join(tables, "function_words.tsv")): FD[w] = float(k); FE[w] = tuple(int(x) for x in cuts.split(","))
    KV = {}
    for r in read_tsv(os.path.join(tables, "function_parts.tsv")): KV[r[0]] = (r[1], r[-1])        # (漢字などの後の型, ひらがなの後の型)
    HD = {w: float(k) for w, k in read_tsv(os.path.join(tables, "hiragana_words.tsv"))}
    p = os.path.join(tables, "function_context.tsv")
    KC = {(r[0], r[1]): r[2] for r in read_tsv(p)} if os.path.exists(p) else {}
    return FD, FE, KV, HD, KC

class RateTokenizer:
    def __init__(self, tables, model=None):
        """tables: 借りた表のフォルダ（data/）。model: build_model.py が作ったフォルダ、または同じ中身の dict"""
        self.FD, self.FE, self.KV, self.HD, self.KC = load_tables(tables)
        self.NF = sum(self.FD.values()); self.maxfd = max(map(len, self.FD))
        if isinstance(model, str):
            d = model; model = json.load(open(os.path.join(d, "params.json"), encoding="utf-8"))
            model["units"] = {w: float(k) for w, k in read_tsv(os.path.join(d, "units.tsv"))}
            model["EN"] = {}; model["SB"] = {}
            for ch, e, sb in read_tsv(os.path.join(d, "context.tsv")): model["EN"][ch] = float(e); model["SB"][ch] = float(sb)
        m = model
        self.units = dict(m.get("units", {}))                                          # 内容のかたまり -> 回数（生の文章から数えたもの）
        for w, k in self.HD.items(): self.units[w] = self.units.get(w, 0.0) + m.get("hd_scale", 5.0) * k   # ひらがなの表を足す
        self.NC = sum(self.units.values()) or 1.0
        self.EN, self.SB = m["EN"], m["SB"]                                            # 「を」を物差しにした文脈の判定
        self.me, self.se, self.ms, self.ss, self.smax = m["stats"]
        self.alpha, self.rho, self.gF, self.wj = m["alpha"], m["rho"], m["gF"], m["wj"]
        self.seam = m.get("seam", True); self.fprio = m.get("fprio", os.environ.get("FPRIO", "1") == "1")

    def decode(self, T, units=None, NC=None):
        """-> [(start, end, kind)]  kind: C 内容 / F 機能語（つなげた機能語の 1 部品） / P 記号"""
        cu = self.units if units is None else units; NC = self.NC if NC is None else NC
        n = len(T); pun = [is_punct(ch) for ch in T]; must = [False] * (n + 1); forb = [False] * (n + 1)
        lu = math.log(self.alpha / NC); lr = math.log(self.rho)
        for i in range(1, n):                                           # 検査: 必ず切る所・切ってはいけない所
            if T[i] == "を" or T[i - 1] == "を" or (T[i - 1] in CASE_CHARS and is_kanji(T[i])) or pun[i] or pun[i - 1]: must[i] = True
            elif is_attach_only(T[i]): forb[i] = True
        fstart = [False] * (n + 1)                                      # 機能語優先: 漢字・カタカナの直後に格助詞が始まるなら、内容語はそこで終わる
        if self.fprio:
            for j in range(1, n):
                if not is_hiragana(T[j - 1]) and not pun[j - 1]:
                    for m in range(1, min(self.maxfd, n - j) + 1):
                        w = T[j:j + m]
                        if w in self.FD and T[j:j + self.FE[w][0]] in CASE_PARTICLES: fstart[j] = True; break
        en = lambda i: (self.EN.get(T[i - 1], self.me) - self.me) / self.se if i > 0 else 0.0
        sb = lambda j: self.smax if j >= n or pun[j] else (self.SB.get(T[j], self.ms) - self.ms) / self.ss
        NEG = -1e18; dC = [NEG] * (n + 1); dF = [NEG] * (n + 1); bC = [None] * (n + 1); bF = [None] * (n + 1); dC[0] = 0.0
        for i in range(n):
            vc, vf = dC[i], dF[i]; best = vc if vc >= vf else vf
            if best <= NEG / 2: continue
            fromF = vf > vc
            if pun[i] or forb[i]:
                if pun[i] or (dC[i + 1] <= NEG / 2 and dF[i + 1] <= NEG / 2):
                    if best > dC[i + 1]: dC[i + 1] = best; bC[i + 1] = (i, fromF, None)
                continue
            j = i + 1
            seam = False                                                # 見たことのないかたまりは、ひらがな→漢字・カタカナの変わり目をまたがない
            while j <= n and j - i <= 12:                               # 内容のかたまり: 出現率（見たことがなければ、長いほど低い）
                if j - i >= 2 and is_hiragana(T[j - 2]) and not is_hiragana(T[j - 1]): seam = True
                c = cu.get(T[i:j], 0)
                if seam and not c and self.seam: j += 1; continue
                v = best + (math.log((c + self.alpha) / NC) if c else lu + (j - i - 1) * lr)
                if v > dC[j]: dC[j] = v; bC[j] = (i, fromF, None)
                if j < n and (must[j] or pun[j] or fstart[j]): break
                j += 1
            if vc > NEG / 2:                                            # 機能語: 直前が機能語なら置けない（規則 1）
                for m in range(1, min(self.maxfd, n - i) + 1):
                    w = T[i:i + m]; k = self.FD.get(w)
                    if k:
                        v = vc + math.log(k / self.NF) + self.gF + self.wj * (en(i) + sb(i + m))
                        if v > dF[i + m]: dF[i + m] = v; bF[i + m] = (i, False, self.FE[w])
        out = []; j = n; isF = dF[n] > dC[n]
        while j > 0:
            i, pf, ends = (bF if isF else bC)[j]
            if ends is None: out.append((i, j, "P" if pun[i] else "C"))
            else:
                s0 = i; parts = []
                for e in ends: parts.append((s0, i + e, "F")); s0 = i + e
                out += parts[::-1]
            j = i; isF = pf
        return out[::-1]

    def kind(self, w, before):
        """機能語の部品 w の型。before: 直前の字。N 名詞に付く / V 述語に付く"""
        if (w, before) in self.KC: return self.KC[(w, before)]
        k = self.KV.get(w)
        return "N" if k is None else k[1] if before and is_hiragana(before) else k[0]

    def to_units(self, T):
        """-> [(text, kind)]  kind: content / function（名詞に付く、つなげた機能語） / predicate（内容 + 述語に付く機能語） / punct"""
        out = []; pf = False
        for a, b, k in self.decode(T):
            w = T[a:b]; f = k == "F"
            if f and out and (pf or self.kind(w, T[a - 1] if a else "") == "V"):
                out[-1] = (out[-1][0] + w, out[-1][1] if out[-1][1] == "function" else "predicate")
            else: out.append((w, "function" if f else "punct" if k == "P" else "content"))
            pf = f
        return out

    def show(self, text):
        lines = []
        for sent in re.findall(r"[^。！？\n]+[。！？]?", text):
            sent = sent.strip()
            if sent: lines.append(" ".join("‹" + w + "›" if k == "function" else w for w, k in self.to_units(sent)))
        return "\n".join(lines)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3: raise SystemExit("usage: python rate_tokenizer.py MODEL_DIR 文章 …   （文章の代わりに - で標準入力）")
    tk = RateTokenizer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), sys.argv[1])
    print(tk.show(sys.stdin.read() if sys.argv[2] == "-" else "\n".join(sys.argv[2:])))
