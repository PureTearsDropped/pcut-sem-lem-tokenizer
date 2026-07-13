#!/usr/bin/env python3
"""accessor_variety.py — Harris-style accessor variety (branching count) as a
LANGUAGE-AGNOSTIC boundary signal.

The number of DISTINCT characters that can precede / follow a character measures
how *free* the connection is:
    high variety -> free connection  = a boundary is likely   (CN 的, JP を)
    low  variety -> fixed connection = welded, no boundary     (JP ゃ, CN 題 in 問題)

This is the SAME axis in every language (verified on EN / JP / CN: a single
shared weight sign detects boundaries in all three). It only appears to "flip"
under a *closed-class* framing — a closed class is few-typed by phonology (JP
small kana) but many-typed by grammar (CN particles). Under a *boundary* framing
the sign never flips: high variety = boundary, always.

Counts are normalised by sqrt(frequency) to remove the trivial confound that
frequent characters simply have more observed neighbours.

Also exposes is_attach_only(): the closed (~15 char) orthographic set that can
never start a Japanese token (small kana / long mark / iteration mark). Their
left-variety is so low they are best *enumerated* (Unicode), not learned — and
enforce_orthography() applies exactly that constraint to a segmentation.

Looking at two adjacent characters from both sides (bigram accessor variety) adds
signal on top of the single-char view; the best context ORDER tracks the unit
length of the language (JP≈1, CN≈2, spaceless EN≈3). The left/right varieties are
two independent DIRECTIONAL channels whose 2x2 gives four binding states
(isolated / binds-right / binds-left / internal).

USAGE:
    from accessor_variety import (neighbor_variety, boundary_score,
        multiorder_boundary_score, directional_scores, directional_render,
        enforce_orthography)
    lvar, rvar = neighbor_variety(text)          # dict: distinct left/right neighbours
    score = boundary_score(text)                 # order-1 boundary score
    score = multiorder_boundary_score(text, orders=(1, 2))   # + bigram context
    lc, rc = directional_scores(text)            # left-cut / right-cut channels
    print(directional_render(text, sub=(0, 60))) # 4-state markers between chars
    toks  = enforce_orthography(toks)            # drop impossible boundaries (JP)

    python accessor_variety.py                   # demo on the configured corpus
"""
import math, unicodedata
from collections import Counter, defaultdict
import numpy as np


def neighbor_variety(text):
    """Return (left_var, right_var): dicts char -> number of distinct neighbours."""
    L = defaultdict(set); R = defaultdict(set)
    for i, c in enumerate(text):
        if i:
            L[c].add(text[i-1]); R[text[i-1]].add(c)
    return ({c: len(s) for c, s in L.items()}, {c: len(s) for c, s in R.items()})


def boundary_score(text, normalise=True):
    """Per-position boundary score; score[i] high => boundary likely before char i.

    Combines the right-variety of the left char (its accessors when it is a word
    end) and the left-variety of the right char (its accessors when it is a word
    start). With normalise=True each is divided by sqrt(freq)."""
    tot = Counter(text)
    Lv, Rv = neighbor_variety(text)
    n = len(text); s = np.zeros(n)
    for i in range(1, n):
        a, b = text[i-1], text[i]
        ra = Rv.get(a, 0); lb = Lv.get(b, 0)
        if normalise:
            ra /= math.sqrt(tot[a]); lb /= math.sqrt(tot[b])
        s[i] = ra + lb
    return s


def _kgram_neighbor_sets(text, k):
    """(gram_count, left_sets, right_sets) for every k-gram in text."""
    n = len(text); gram = Counter(); Lk = defaultdict(set); Rk = defaultdict(set)
    for i in range(n - k + 1):
        g = text[i:i+k]; gram[g] += 1
        if i:        Lk[g].add(text[i-1])   # char before the k-gram
        if i+k < n:  Rk[g].add(text[i+k])   # char after the k-gram
    return gram, Lk, Rk


def _rank01(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / max(len(x), 1)


def multiorder_boundary_score(text, orders=(1, 2), normalise=True):
    """Boundary score that looks at TWO adjacent characters (and beyond) from
    both sides: for each context ORDER k it adds the right-variety of the k-gram
    ending before the gap and the left-variety of the k-gram starting at it, then
    rank-sums the orders. The best order tracks the language's unit length
    (JP≈1, CN≈2, spaceless EN≈3) — pass `orders` to match. Returns np.array,
    score[i] high => boundary likely before char i."""
    n = len(text); acc = np.zeros(n)
    for k in orders:
        gram, Lk, Rk = _kgram_neighbor_sets(text, k)
        s = np.zeros(n)
        for i in range(1, n):
            sl = sr = 0.0
            if i >= k:
                g = text[i-k:i]; d = math.sqrt(gram.get(g, 1)) if normalise else 1
                sl = len(Rk.get(g, ())) / d
            if i + k <= n:
                g = text[i:i+k]; d = math.sqrt(gram.get(g, 1)) if normalise else 1
                sr = len(Lk.get(g, ())) / d
            s[i] = sl + sr
        acc += _rank01(s)
    return acc


def directional_scores(text, normalise=True):
    """Two INDEPENDENT channels: (left_cut, right_cut). left_cut[i] high => a
    boundary is likely BEFORE char i (its left-variety = accessors as a word
    start); right_cut[i] high => boundary AFTER char i (its right-variety as a
    word end). The 2x2 of these gives the four binding types:
        both cut = isolated / left-only = binds-right / right-only = binds-left /
        neither = internal."""
    tot = Counter(text); Lv, Rv = neighbor_variety(text)
    n = len(text); lc = np.zeros(n); rc = np.zeros(n)
    for i, c in enumerate(text):
        d = math.sqrt(tot[c]) if normalise else 1
        lc[i] = Lv.get(c, 0) / d; rc[i] = Rv.get(c, 0) / d
    return lc, rc


def directional_render(text, sub=None, q=0.5, syms=('┃', '﹥', '﹤', '·')):
    """Render text[sub[0]:sub[1]] with a marker in every gap showing the 4-way
    binding state, decided from the two adjacent chars' cut preferences
    thresholded at quantile q (higher q = fewer cuts). Global statistics are used
    even when only a slice is rendered. syms = (both-cut, left-char-ends-only,
    right-char-starts-only, neither)."""
    lc, rc = directional_scores(text)
    tl = np.quantile(lc[lc > 0], q); tr = np.quantile(rc[rc > 0], q)
    a, b = sub or (0, len(text))
    out = [text[a]]
    for i in range(a + 1, b):
        ar = rc[i-1] > tr        # left char wants a boundary after it
        bl = lc[i]   > tl        # right char wants a boundary before it
        out.append(syms[0] if (ar and bl) else syms[1] if ar else syms[2] if bl else syms[3])
        out.append(text[i])
    return ''.join(out)


def is_attach_only(c):
    """True for the closed set that cannot start a Japanese token: small kana
    (ゃゅょっ…), prolonged sound mark (ー), iteration marks (々ゝゞ…)."""
    nm = unicodedata.name(c, '')
    return (('SMALL' in nm and ('HIRAGANA' in nm or 'KATAKANA' in nm))
            or 'PROLONGED SOUND MARK' in nm or 'ITERATION MARK' in nm)


def enforce_orthography(tokens):
    """Merge any token starting with an attach-only char into its predecessor,
    removing orthographically impossible boundaries. Language-agnostic: a no-op
    where no such characters occur (e.g. Chinese, English)."""
    out = []
    for t in tokens:
        if out and t and is_attach_only(t[0]): out[-1] += t
        else: out.append(t)
    return out


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from corpus import load
    text = load()
    Lv, _ = neighbor_variety(text); tot = Counter(text)
    ranked = sorted(((c, Lv.get(c, 0)/math.sqrt(tot[c])) for c in tot if tot[c] >= 100),
                    key=lambda x: x[1])
    fmt = lambda xs: ' '.join(f'{c}:{v:.1f}' for c, v in xs)
    print("left-variety / sqrt(freq)  — low = welded / attach-like (never a boundary):")
    print('  ' + fmt(ranked[:15]))
    print("high = free / boundary-like (its own token):")
    print('  ' + fmt(ranked[-15:]))
    print(f"\nattach-only (enumerated, Unicode) among them: "
          + ' '.join(c for c, _ in ranked if is_attach_only(c)))
    print("\ndirectional 4-state between chars "
          "(┃both-cut ﹥left-binds ﹤right-binds ·internal):")
    print('  ' + directional_render(text, sub=(400, 460), q=0.6))
