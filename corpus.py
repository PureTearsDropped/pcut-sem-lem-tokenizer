#!/usr/bin/env python3
"""corpus.py — data-agnostic corpus loader. NO corpus filenames hardcoded.

Specify the corpus at run time:
  - env var SEDTOK_CORPUS : space/colon-separated text file paths
  - or a `corpus.txt`     : one path per line (# comments ok)

    export SEDTOK_CORPUS="a.txt b.txt c.txt"
    python best_tokenizer.py

Files are read as Aozora-Bunko cp932 and the header/底本-footer/《ruby》 markup
is stripped (pass encoding=... / raw=True to change)."""
import os, re

def corpus_paths():
    env = os.environ.get('SEDTOK_CORPUS')
    if env:
        return [p for p in re.split(r'[:\s]+', env.strip()) if p]
    if os.path.exists('corpus.txt'):
        return [l.strip() for l in open('corpus.txt', encoding='utf-8')
                if l.strip() and not l.lstrip().startswith('#')]
    raise SystemExit(
        "コーパス未設定。環境変数 SEDTOK_CORPUS にテキストのパスを渡すか、"
        "corpus.txt に1行1パスで指定してください（cp932/Aozora形式を想定）。")

def clean_aozora(raw, encoding='cp932'):
    t = raw.decode(encoding, errors='ignore')
    lines = t.split('\r\n')
    dash = [i for i, ln in enumerate(lines) if re.match(r'^-{10,}$', ln)]
    start = dash[1] + 1 if len(dash) >= 2 else 0
    end = len(lines)
    for i in range(start, len(lines)):
        if lines[i].startswith('底本'): end = i; break
    t = '\n'.join(lines[start:end])
    t = re.sub(r'《[^》]*》', '', t); t = re.sub(r'［＃[^］]*］', '', t)
    return re.sub(r'\n+', '\n', t.replace('｜', '')).strip()

def load(paths=None, encoding='cp932', raw=False):
    """Concatenated cleaned corpus text from the configured paths."""
    paths = paths or corpus_paths()
    def one(p):
        b = open(p, 'rb').read()
        return b.decode(encoding, errors='ignore') if raw else clean_aozora(b, encoding)
    return '\n'.join(one(p) for p in paths)
