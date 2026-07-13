#!/usr/bin/env python3
"""reproduce.py — コーパスから全信号キャッシュ(jp_*.npy)を再生成し、F1 を表示する。

前提（再現条件）:
  - コーパス: 環境変数 SEDTOK_CORPUS か corpus.txt で指定（README の作品と同一版であること）
  - CUDA GPU: 5本中4本は小さなモデルを学習する（seed 固定だが CUDA 演算に微小な非決定性あり）
  - fugashi + unidic_lite: 正解の形態素境界。辞書が違うと gold が変わり数値もずれる

    SEDTOK_CORPUS="a.txt b.txt c.txt" python reproduce.py
"""
import os, sys, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
GEN = [
    ('_save_3char.py',     'jp_trisur, jp_geo3   [CPU]'),
    ('jp_distribution.py', 'jp_sur, jp_ent       [GPU]'),
    ('sed_invariants.py',  'jp_aso               [GPU]'),
    ('sed_rnn_state.py',   'jp_carry             [GPU, 数分]'),
    ('multi_horizon.py',   'jp_h4, jp_h1         [GPU]'),
]
for i, (s, p) in enumerate(GEN, 1):
    print(f"[{i}/{len(GEN)}] {s:20s} -> {p}", flush=True)
    subprocess.run([PY, '-u', s], check=True)
import best_tokenizer as b
f1, rate = b.f1_vs_gold()
print(f"\n=== best_tokenizer 形態素境界 F1 {f1:.4f} (gold rate {rate:.3f}) ===")
print("参照値 0.868 前後。学習を含むため環境差 ±0.005 程度は許容。")
