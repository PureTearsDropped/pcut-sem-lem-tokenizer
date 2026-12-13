#!/usr/bin/env python3
"""rule_tokenizer.py — rules.tsv を読んで当てはめるトークナイザ（試作）。

規則そのものは rules.tsv に一行ずつ書く。このファイルは、その規則を読んで当てはめる仕組みだけを持つ。
数（どの機能語が何の後に来るか、どの語尾がどれだけ出るか）は data/ の表から引く。

  python rule_tokenizer.py MODEL_DIR "文章"
  python rule_tokenizer.py MODEL_DIR "文章" --rules rules.tsv --tables data
"""
import math, os, re
from collections import Counter, defaultdict
from rate_tokenizer import RateTokenizer, read_tsv, is_hiragana, is_kanji, is_punct, is_attach_only, _name

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_CLASSES = {"助動詞", "接続助詞", "終助詞"}

def parse_set(x):
    """{は,が} / {はが} -> 字や文字列の集合"""
    body = x[1:-1]
    return set(body.split(",")) if "," in body else set(body)

def char_match(pat, ch):
    """boundary 規則の、1 字の当てはめ"""
    if pat == "*": return True
    if ch is None: return False
    if pat == "kanji": return is_kanji(ch)
    if pat == "hiragana": return is_hiragana(ch)
    if pat == "katakana": return "KATAKANA" in _name(ch)
    if pat == "punct": return is_punct(ch)
    if pat == "attach": return is_attach_only(ch)
    if pat.startswith("{"): return ch in parse_set(pat)
    return ch == pat

def read_rules(path):
    rules = []
    for ln in open(path, encoding="utf-8"):
        if not ln.strip() or ln.startswith("#"): continue
        f = ln.rstrip("\n").split("\t")
        rules.append({"id": f[0], "kind": f[1], "left": f[2], "right": f[3], "action": f[4], "note": f[5] if len(f) > 5 else ""})
    return rules

class RuleTokenizer(RateTokenizer):
    def __init__(self, model, tables=None, rules=None, lam=1.0):
        tables = tables or os.path.join(HERE, "data"); super().__init__(tables, model)
        self.rules = read_rules(rules or os.path.join(HERE, "rules.tsv")); self.lam = lam
        has = lambda kind, action: [r for r in self.rules if r["kind"] == kind and r["action"] == action]
        self.boundary = [r for r in self.rules if r["kind"] == "boundary"]
        self.f_join, self.f_forbid = bool(has("function", "join")), bool(has("function", "forbid"))
        self.f_pairs = has("function", "pairs")
        if self.f_pairs:                                                 # 規則 2: 機能語の後の機能語は、部品の組が表にあるときだけ
            pm = int(self.f_pairs[0]["right"]) if self.f_pairs[0]["right"].isdigit() else 1
            self.pairs = {(x, y) for x, y, k in read_tsv(os.path.join(tables, "function_pairs.tsv")) if int(k) >= pm}
        self.c_end = [(r["left"], parse_set(r["right"])) for r in has("content", "end")]
        self.c_join = bool(has("content", "join"))
        self.u_forbid = [(r["left"], r["right"]) for r in has("unseen", "forbid")]
        self.decide = bool(has("reading", "decide"))
        self.use_class = bool(has("class", "table"))
        self.resplit_on = bool(has("resplit", "longest"))
        # tables
        self.E, self.NT = {}, {}
        for t, k, nk in read_tsv(os.path.join(tables, "endings.tsv")): self.E[t] = float(k); self.NT[t] = float(nk)
        self.NE = sum(self.E.values()) or 1.0
        self.HK = {w: k for w, k, n in read_tsv(os.path.join(tables, "hiragana_kinds.tsv"))}
        self.before = defaultdict(Counter); self.cls = defaultdict(Counter)
        for w, c, b, k in read_tsv(os.path.join(tables, "function_rules.tsv")): self.before[w][b] += int(k); self.cls[(w, b)][c] += int(k)
        if not self.f_join: self.FD = {w: k for w, k in self.FD.items() if len(self.FE[w]) == 1}; self.NF = sum(self.FD.values()); self.maxfd = max(map(len, self.FD))

    # ---- 規則の当てはめに使う小さな問い ----
    def p_before(self, w, b):
        c = self.before.get(w)
        if not c: return math.log(1 / 3)
        return math.log((c[b] + 0.5) / (c["N"] + c["V"] + c["P"] + 1.5))
    def split_tail(self, w):
        k = len(w)
        while k > 0 and is_hiragana(w[k - 1]): k -= 1
        return k
    def states(self, w):
        """内容語の読み: [(N or V, 重み)]"""
        if all(is_hiragana(c) for c in w): return [("V" if self.HK.get(w) == "V" else "N", 0.0)]
        k = self.split_tail(w); t = w[k:]
        if not (0 < k < len(w) and all(is_kanji(c) for c in w[:k]) and t in self.E): return [("N", 0.0)]
        a, b = self.E[t] + 0.5, self.NT.get(t, 0) + 0.5
        if self.decide: return [("V", math.log(a / (a + b))), ("N", math.log(b / (a + b)))]
        return [("V" if a > b else "N", 0.0)]
    def unseen_ok(self, T, i, j):
        for left, right in self.u_forbid:
            if left == "*" and right.startswith("{"):
                st = parse_set(right)
                if any(T[q] in st for q in range(i + 1, j)): return False
            else:
                if any(char_match(left, T[q - 1]) and char_match(right, T[q]) for q in range(i + 1, j)): return False
        return True

    def decode(self, T):
        """-> [(start, end, kind)]  kind: C 内容 / F 機能語の部品 / P 記号。self.last_state に内容語の読み（N / V）"""
        cu = self.units; NC = self.NC; n = len(T); pun = [is_punct(ch) for ch in T]
        must = [False] * (n + 1); forb = [False] * (n + 1)
        for i in range(1, n):
            for r in self.boundary:
                if char_match(r["left"], T[i - 1]) and char_match(r["right"], T[i]):
                    if r["action"] == "cut": must[i] = True
                    elif r["action"] == "nocut" and not must[i]: forb[i] = True
        stop = [False] * (n + 1)
        for left, st in self.c_end:
            for j in range(1, n):
                if char_match(left, T[j - 1]) and not pun[j - 1]:
                    for m in range(1, min(self.maxfd, n - j) + 1):
                        w = T[j:j + m]
                        if w in self.FD and T[j:j + self.FE[w][0]] in st: stop[j] = True; break
        lu = math.log(self.alpha / NC); lr = math.log(self.rho)
        en = lambda i: (self.EN.get(T[i - 1], self.me) - self.me) / self.se if i > 0 else 0.0
        sb = lambda j: self.smax if j >= n or pun[j] else (self.SB.get(T[j], self.ms) - self.ms) / self.ss
        NEG = -1e18; S = {k: [NEG] * (n + 1) for k in "NVFP"}; B = {k: [None] * (n + 1) for k in "NVFP"}; S["P"][0] = 0.0
        for i in range(n):
            bk = max("NVFP", key=lambda k: S[k][i]); best = S[bk][i]
            if best <= NEG / 2: continue
            if pun[i] or forb[i]:
                if pun[i] or all(S[k][i + 1] <= NEG / 2 for k in "NVF"):
                    if best > S["P"][i + 1]: S["P"][i + 1] = best; B["P"][i + 1] = (i, bk, None)
                continue
            j = i + 1
            while j <= n and j - i <= 12:                                # 内容語
                w = T[i:j]; c = cu.get(w, 0)
                if c or self.unseen_ok(T, i, j):
                    v = best + (math.log((c + self.alpha) / NC) if c else lu + (j - i - 1) * lr)
                    if self.c_join:                                      # 規則 6: 漢字の語幹 + 語尾
                        k = self.split_tail(w)
                        if 0 < k < len(w) and all(is_kanji(ch) for ch in w[:k]) and w[k:] in self.E:
                            cs = cu.get(w[:k], 0); v = max(v, best + (math.log((cs + self.alpha) / NC) if cs else lu + (k - 1) * lr) + math.log(self.E[w[k:]] / self.NE))
                    for st, pst in self.states(w):                       # 規則 7: 読みを残す
                        if v + pst > S[st][j]: S[st][j] = v + pst; B[st][j] = (i, bk, None)
                if j < n and (must[j] or pun[j] or stop[j]): break
                j += 1
            for m in range(1, min(self.maxfd, n - i) + 1):               # 機能語
                w = T[i:i + m]; k = self.FD.get(w)
                if not k: continue
                first = T[i:i + self.FE[w][0]]
                for pk in ("NVP" if self.f_forbid else "NVPF"):          # 規則 2: 機能語の直後には置かない / 組が表にあるときだけ置く
                    if S[pk][i] <= NEG / 2: continue
                    if pk == "F" and self.f_pairs:
                        ps, _, pe = B["F"][i]; last = T[ps + (pe[-2] if len(pe) > 1 else 0):i]
                        if (last, first) not in self.pairs: continue
                    v = S[pk][i] + math.log(k / self.NF) + self.gF + self.wj * (en(i) + sb(i + m)) + self.lam * self.p_before(first, "F" if pk == "F" else pk)
                    if v > S["F"][i + m]: S["F"][i + m] = v; B["F"][i + m] = (i, pk, self.FE[w])
        out = []; j = n; st = max("NVFP", key=lambda k: S[k][n]); self.last_state = {}
        while j > 0:
            i, pk, ends = B[st][j]
            if ends is None:
                out.append((i, j, "P" if pun[i] else "C"))
                if st in "NV": self.last_state[i] = st
            else:
                s0 = i; parts = []
                for e in ends: parts.append((s0, i + e, "F")); s0 = i + e
                out += parts[::-1]
            j = i; st = pk
        out = out[::-1]
        return self.resplit(T, out) if self.resplit_on else out

    def resplit(self, T, dec):
        """規則 14: 内容語を 1 字にばらし、辞書の長いものからつなぎ直す"""
        kind = lambda ch: "K" if "KATAKANA" in _name(ch) or ch == "ー" else "L" if ("LATIN" in _name(ch) or "DIGIT" in _name(ch)) else ch
        out = []
        for s, e, kd in dec:
            if kd != "C" or e - s < 2: out.append((s, e, kd)); continue
            atoms = []; i = s
            while i < e:
                j = i + 1
                if kind(T[i]) in "KL":
                    while j < e and kind(T[j]) == kind(T[i]): j += 1
                atoms.append((i, j)); i = j
            q = e
            while q > s and is_hiragana(T[q - 1]): q -= 1
            if s < q < e and T[q:e] in self.E and is_kanji(T[q - 1]):    # 語尾は語幹ごと
                r = q - 1
                while r > s and is_kanji(T[r - 1]): r -= 1
                atoms = [a for a in atoms if a[1] <= r] + [(r, e)]
            pieces = []; a = 0
            while a < len(atoms):
                bst = a
                for b in range(len(atoms) - 1, a, -1):
                    if self.units.get(T[atoms[a][0]:atoms[b][1]], 0) >= 2: bst = b; break
                pieces.append((atoms[a][0], atoms[bst][1], bst > a or atoms[a][1] - atoms[a][0] > 1)); a = bst + 1
            g = []
            for p in pieces:                                             # 知らない 1 字は、隣どうしまとめたまま
                if g and not p[2] and not g[-1][2]: g[-1] = (g[-1][0], p[1], False)
                else: g.append(p)
            st = self.last_state.get(s, "N")
            for a2, b2, _ in g: out.append((a2, b2, "C")); self.last_state[a2] = st if b2 == e else "N"
        return out

    # ---- 単位 ----
    def is_pred(self, w, b):
        """規則 9, 10: 前に来たもので分類を引き、述語に付くものか"""
        if not self.use_class: return False
        c = self.cls.get((w, b)) or self.cls.get((w, "N"))
        return bool(c) and c.most_common(1)[0][0] in PRED_CLASSES
    def unit_starts(self, T, dec, predicate=True):
        """単位の始まり。predicate=False なら、内容語と（つなげた）機能語だけで切る"""
        p = set(); pf = False; prevk = "P"
        for s, e, k in dec:
            f = k == "F"
            if not (f and (pf or (predicate and self.is_pred(T[s:e], prevk)))): p.add(s)
            prevk = "F" if f else "P" if k == "P" else self.last_state.get(s, "N"); pf = f
        return p - {0}
    def show(self, text, predicate=True):
        lines = []
        for T in re.findall(r"[^。！？\n]+[。！？]?", text):
            T = T.strip()
            if not T: continue
            out = []; pf = False; prevk = "P"
            for s, e, k in self.decode(T):
                w = T[s:e]; f = k == "F"
                if f and out and (pf or (predicate and self.is_pred(w, prevk))): out[-1] = (out[-1][0] + w, out[-1][1])
                else: out.append((w, "f" if f else "c"))
                prevk = "F" if f else "P" if k == "P" else self.last_state.get(s, "N"); pf = f
            lines.append(" ".join("‹" + w + "›" if k == "f" else w for w, k in out))
        return "\n".join(lines)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("text", nargs="+"); ap.add_argument("--rules"); ap.add_argument("--tables")
    ap.add_argument("--tokens", action="store_true", help="述語にまとめず、内容語と機能語だけで切る")
    a = ap.parse_args(); tk = RuleTokenizer(a.model, a.tables, a.rules)
    print(tk.show("\n".join(a.text), predicate=not a.tokens))
