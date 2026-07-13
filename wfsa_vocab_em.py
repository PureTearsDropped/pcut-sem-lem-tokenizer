#!/usr/bin/env python3
"""wfsa_vocab_em.py — engine ② (vocabulary EM) whose lexicon IS a weighted
finite-state automaton (acyclic WFSA / weighted trie), not a flat word list.

  states      = trie nodes ("how far into a valid token you are")
  transitions = the next character  (the character-combination rules)
  final state = carries the token's EM log-weight
  segment     = shortest path (Viterbi) through the automaton

Same result as a flat-dictionary Unigram-EM, but the lexicon is stored compactly
(shared prefixes; ~2-3x smaller for CJK, more for alphabetic scripts) and it
generalises along automaton paths. Key properties:

  - LONG tokens are almost free: they just extend existing paths, adding few
    states — so a 32/64-char vocabulary costs nothing extra to store.
  - Cost is TRAINING-only: building the vocabulary counts substrings O(n*MAXL)
    and EM re-segments. INFERENCE is just walking the automaton — fast and
    INDEPENDENT of MAXL (matches() breaks as soon as no transition exists).

Best for alphabetic scripts (English etc.) where boundaries need a lexicon;
logographic scripts (CJK) are better served by local rules — see
accessor_variety.py. β is the word-count prior (promotes splitting).

USAGE:
    from wfsa_vocab_em import build_wfsa_em, segment
    lex, floor, maxlen = build_wfsa_em(train_text, V=10000)
    tokens = segment(text, lex, floor, maxlen, beta=4.0)   # beta: English needs ~4

    python wfsa_vocab_em.py            # demo on the configured corpus
"""
import math
from collections import Counter


class WFSALexicon:
    """Weighted acyclic automaton (weighted trie) over tokens."""
    def __init__(self):
        self.children = [{}]      # children[state][char] = next state
        self.weight = [None]      # weight[state] = log-weight if a token ends here

    def _new(self):
        self.children.append({}); self.weight.append(None); return len(self.children) - 1

    def add(self, token, w):
        s = 0
        for c in token:
            nxt = self.children[s].get(c)
            if nxt is None:
                nxt = self._new(); self.children[s][c] = nxt
            s = nxt
        self.weight[s] = w

    def matches(self, text, i, maxlen):
        """Yield (length, weight) for every token starting at position i, by
        walking the automaton. Stops as soon as no transition exists, so cost is
        the real match depth — NOT maxlen."""
        s = 0; n = len(text)
        for L in range(1, maxlen + 1):
            if i + L > n: break
            nxt = self.children[s].get(text[i + L - 1])
            if nxt is None: break
            s = nxt
            if self.weight[s] is not None: yield L, self.weight[s]

    @property
    def num_states(self): return len(self.children)

    @property
    def num_final(self): return sum(1 for w in self.weight if w is not None)

    def flat_chars(self):
        """Total characters the same vocabulary would take as a flat list."""
        tot = [0]
        def walk(s, depth):
            if self.weight[s] is not None: tot[0] += depth
            for nx in self.children[s].values(): walk(nx, depth + 1)
        walk(0, 0); return tot[0]


def _viterbi(text, lex, floor, beta, maxlen):
    N = len(text); dp = [-1e18] * (N + 1); bk = [1] * (N + 1); dp[0] = 0.0
    for i in range(N):
        if dp[i] <= -1e17: continue
        base = dp[i] + beta
        if base + floor > dp[i + 1]: dp[i + 1] = base + floor; bk[i + 1] = 1  # 1-char fallback
        for L, w in lex.matches(text, i, maxlen):
            if base + w > dp[i + L]: dp[i + L] = base + w; bk[i + L] = L
    seg = []; j = N
    while j > 0: L = bk[j]; seg.append(text[j - L:j]); j -= L
    return seg[::-1]


def build_wfsa_em(train, V=10000, MAXL=12, MINC=3, iters=4):
    """EM-train a vocabulary on `train` and return (WFSALexicon, floor, MAXL)."""
    n = len(train); cnt = Counter()
    for L in range(1, MAXL + 1):
        for i in range(n - L + 1): cnt[train[i:i+L]] += 1
    singles = {w for w in cnt if len(w) == 1}
    budget = max(0, V - len(singles))
    multi = sorted(((w, c) for w, c in cnt.items() if len(w) >= 2 and c >= MINC),
                   key=lambda x: -x[1])[:budget]
    vocab = {w for w, _ in multi} | singles
    tot = sum(cnt[w] for w in vocab)
    logp = {w: math.log(cnt[w] / tot) for w in vocab}
    floor = math.log(0.1 / tot)
    for _ in range(iters):
        lex = WFSALexicon()
        for w, lw in logp.items(): lex.add(w, lw)
        used = Counter()
        for b in range(0, n, 4000):
            used.update(_viterbi(train[b:min(b+4000, n)], lex, floor, 0.0, MAXL))
        tot = sum(used.values())
        logp = {w: math.log((used[w] + 0.1) / tot) for w in logp if used[w] > 0 or len(w) == 1}
    lex = WFSALexicon()
    for w, lw in logp.items(): lex.add(w, lw)
    return lex, floor, MAXL


def segment(text, lex, floor, maxlen, beta=0.0):
    """Viterbi-segment `text` with the automaton. Cost is independent of maxlen."""
    out = []
    for b in range(0, len(text), 4000):
        out += _viterbi(text[b:min(b+4000, len(text))], lex, floor, beta, maxlen)
    return out


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from corpus import load
    text = load()
    lex, floor, ML = build_wfsa_em(text[:200000], V=10000)
    flat = lex.flat_chars()
    print(f"WFSA lexicon: {lex.num_final} tokens | flat {flat} chars "
          f"-> {lex.num_states} states ({flat / max(lex.num_states, 1):.1f}x smaller)")
    seg = segment(text[400:520], lex, floor, ML, beta=0.0)
    print("sample segmentation:\n  " + '|'.join(seg))
