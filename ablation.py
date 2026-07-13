#!/usr/bin/env python3
"""ablation.py — 「本当にセデニオンを使っているのか？」への実測回答。

8信号アンサンブル (best_tokenizer.py) から信号を抜き差しして F1 を測る。
とくに **結合子 ||(xy)z - x(yz)||** は結合的な代数(実・複素・四元数)では
恒等的にゼロの量なので、これが単独でランダム床を上回り、抜くと F1 が
下がるなら「非結合性が境界情報を運んでいる」ことの直接の証拠になる。

前提: 信号キャッシュ jp_*.npy が生成済み (reproduce.py 参照) で、
コーパスの指定順がキャッシュ生成時と同一であること (信号は文字位置に
整列しているため、順序が違うと全信号がランダム同然に落ちる。
本スクリプトは基準 F1 < 0.80 のときその旨を警告する)。

実測例 (漱石3作・fugashi/unidic_lite):
    全8信号 (基準)                    F1 = 0.868
    結合子だけ抜く                    F1 = 0.861
    セデニオン限定量2本抜く(aso,carry) F1 = 0.843
    カウント2本のみ(trisur,geo3)      F1 = 0.743
    セデニオン系6本のみ               F1 = 0.843
    結合子 単独                       F1 = 0.694   (ランダム床 = gold率 0.658)
    サプライザル上昇 単独             F1 = 0.801
"""
import sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from best_tokenizer import load_text

def main():
    import fugashi
    text = load_text(); L = len(text)
    def toL(a, off):
        r = np.full(L, np.nan); r[off:off+len(a)] = a; return r
    def rise(x):
        r = np.full(L, np.nan); r[1:] = x[1:]-x[:-1]; return r

    sur = rise(toL(np.load('jp_sur.npy'), 15))
    ent = rise(toL(np.load('jp_ent.npy'), 15))
    aso = np.load('jp_aso.npy')                 # 結合子 (セデニオン限定量)
    carry = -rise(np.load('jp_carry.npy'))      # セデニオンRNNのcarryゲート
    h4 = np.load('jp_h4.npy'); h1 = np.load('jp_h1.npy')
    trisur = np.load('jp_trisur.npy')           # 純カウント
    geo3 = -np.load('jp_geo3.npy')              # 純カウント

    ALL = {'sur': (sur, 1), 'ent': (ent, 1), 'aso': (aso, 1), 'carry': (carry, 1),
           'trisur': (trisur, 1), 'geo3': (geo3, 1), 'h4': (h4, -1), 'h1': (h1, -1)}

    tg = fugashi.Tagger(); gold = np.zeros(L, bool); pos = 0
    for line in text.split('\n'):
        p = pos
        for w in tg(line):
            s = line.find(w.surface, p-pos)
            if s < 0: continue
            gold[pos+s] = True; p = pos+s+len(w.surface)
        pos += len(line)+1

    def f1_of(names):
        feats = [ALL[n] for n in names]
        ok = np.ones(L, bool)
        for a, _ in feats: ok &= ~np.isnan(a)
        ok[:300] = False; ok[-16:] = False
        idx = np.flatnonzero(ok)
        acc = np.zeros(len(idx))
        for a, w in feats:
            v = a[idx]; r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v))
            acc += w * r / len(v)
        truth = gold[idx]; rate = truth.mean()
        thr = np.quantile(acc, 1-rate); pred = acc > thr
        tp = (pred & truth).sum(); fp = (pred & ~truth).sum(); fn = (~pred & truth).sum()
        P, R = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
        return 2*P*R/max(P+R, 1e-9), rate

    cases = [
        ("全8信号 (基準)", ['sur','ent','aso','carry','trisur','geo3','h4','h1']),
        ("結合子だけ抜く", ['sur','ent','carry','trisur','geo3','h4','h1']),
        ("セデニオン限定量2本抜く(aso,carry)", ['sur','ent','trisur','geo3','h4','h1']),
        ("カウント2本のみ(trisur,geo3)", ['trisur','geo3']),
        ("セデニオン系6本のみ", ['sur','ent','aso','carry','h4','h1']),
        ("結合子 単独", ['aso']),
        ("サプライザル上昇 単独", ['sur']),
    ]
    base = None
    for name, ns in cases:
        f1, rate = f1_of(ns)
        if base is None:
            base = f1
            print(f"(ランダム床 = gold率 {rate:.3f})")
        print(f"{name:36s} F1 = {f1:.4f}")
    if base < 0.80:
        print("\n⚠️ 基準F1が0.80未満 — コーパスの指定順がキャッシュ生成時と"
              "違う可能性が高い (信号は文字位置整列。README の順で指定し直すか、"
              "reproduce.py でキャッシュを作り直してください)")

if __name__ == '__main__':
    main()
