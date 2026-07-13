#!/usr/bin/env python3
"""combined_tokenizer.py — ①カッター + ②辞書 を union で束ねた実用トークナイザ。

設計（combined_jp.py の勝ち方を汎用化・GPU不要化）:
  ② WFSA語彙EM (wfsa_vocab_em.py) が「語の端」に境界を打つ = 整列アンカー
  ① accessor-variety (accessor_variety.py) が「語の中」を予測性で割る = 細分化
  境界 = 両者の UNION（merge=繋ぐ、でなく split を足す方向）

なぜ union か:
  - ①単独は promiscuous な平仮名を切りすぎ→勝手な断片で語彙が膨れる。
  - ②のアンカーが断片を語の端に"整列"させるので、細かく割っても語彙が小さいまま。
  - 実測(小GPT・日本語): union が語彙6.5k・perplexity最小で、①単独/②単独より良い生成。
  - 「形態素的に正しい境界≠良いトークン」——LMには過剰切りがむしろ良く、union はそれを
    整列付きで与える。GPUもキャッシュも不要（新しい accessor カッター使用）。

USAGE:
    from combined_tokenizer import combined_segment
    toks = combined_segment(text, cut_rate=0.5)   # cut_rate 大=細かい

    python combined_tokenizer.py            # 設定コーパスでデモ
"""
import numpy as np
from accessor_variety import multiorder_boundary_score
from wfsa_vocab_em import build_wfsa_em, segment as wfsa_segment


def _tok_boundaries(tokens, n):
    b = np.zeros(n, bool); p = 0
    for w in tokens:
        if p < n: b[p] = True
        p += len(w)
    return b

def _split(text, b):
    seg = []; cur = ''
    for p, ch in enumerate(text):
        if b[p] and cur: seg.append(cur); cur = ''
        cur += ch
    if cur: seg.append(cur)
    return seg

def combined_boundaries(text, cut_rate=0.5, orders=(1, 2), V=12000, MAXL=8, train_chars=400000):
    """Boolean boundary array = (② WFSA word anchors) ∪ (① accessor-variety splits)."""
    n = len(text)
    lex, floor, maxlen = build_wfsa_em(text[:train_chars], V=V, MAXL=MAXL)   # ② 辞書
    b_wfsa = _tok_boundaries(wfsa_segment(text, lex, floor, maxlen), n)
    sc = multiorder_boundary_score(text, orders)                            # ① カッター
    thr = np.quantile(sc[1:], 1 - cut_rate)
    b_ac = sc > thr; b_ac[0] = False
    return b_wfsa | b_ac                                                    # union

def combined_segment(text, cut_rate=0.5, orders=(1, 2), V=12000, MAXL=8, train_chars=400000):
    """Tokenize `text` with the ①∪② combined tokenizer. cut_rate ↑ = finer."""
    return _split(text, combined_boundaries(text, cut_rate, orders, V, MAXL, train_chars))


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from corpus import load
    text = load()
    toks = combined_segment(text, cut_rate=0.5)
    V = len(set(toks))
    print(f"combined ①∪② : {len(toks)} tokens, vocab {V}, tok/char {len(toks)/len(text):.3f}")
    print("sample:\n  " + '|'.join(toks[400:440]))
