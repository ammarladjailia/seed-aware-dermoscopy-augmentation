"""Per-class F1 tables (5 seeds, three backbones) on HAM10000 Test and ISIC 2019 Dedup.

Merges seeds 0-2 (results/performance.csv, results_v2/isic2019_dedup_performance.csv)
with seeds 3-4 of EfficientNet-B0 / DeiT-Small (results_v2/phase6/performance.csv).

Usage: python scripts/make_perclass_tables.py --out Article_journal_V1/tables
"""
import argparse
from pathlib import Path

import pandas as pd

POLICIES = ['none', 'classic', 'randaug', 'trivialaug', 'cutout', 'cutmix', 'mixup',
            'cutout_cutmix', 'cutout_mixup', 'cutmix_mixup', 'triple', 'guided']
MODELS = [('resnet50', 'ResNet-50'), ('efficientnet_b0', 'EfficientNet-B0'), ('deit_small', 'DeiT-Small')]
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']


def load(root: Path) -> dict:
    a = pd.read_csv(root / 'results/performance.csv')
    b = pd.read_csv(root / 'results_v2/phase6/performance.csv')
    i = pd.read_csv(root / 'results_v2/isic2019_dedup_performance.csv')
    test = pd.concat([a[a.split == 'test'], b[b.split == 'test']])
    isic = pd.concat([i, b[b.split == 'isic2019_dedup']])
    out = {}
    for name, d in [('ham_test', test), ('isic_dedup', isic)]:
        d = d[d.aug.isin(POLICIES)].drop_duplicates(['model', 'aug', 'seed'])
        n = d.groupby(['model', 'aug']).seed.nunique()
        assert n.min() == n.max() == 5, f'{name}: expected 5 seeds per cell, got {n.min()}-{n.max()}'
        out[name] = d.groupby(['model', 'aug'])[[f'{c}_f1' for c in CLASSES] + ['macro_f1']].mean()
    return out


def render(m: pd.DataFrame) -> str:
    cols = [f'{c}_f1' for c in CLASSES] + ['macro_f1']
    lines = [r'\begin{tabular}{ll' + 'c' * len(cols) + '}', r'\toprule',
             r'\textbf{Model} & \textbf{Policy} & ' + ' & '.join(rf'\textbf{{{c}}}' for c in CLASSES)
             + r' & \textbf{Macro} \\', r'\midrule']
    for k, (key, label) in enumerate(MODELS):
        sub = m.loc[key].loc[POLICIES]
        best = sub.max()
        for pol in POLICIES:
            cells = []
            for c in cols:
                v = sub.loc[pol, c]
                s = f'{v:.3f}'
                cells.append(rf'\textbf{{{s}}}' if round(v, 3) == round(best[c], 3) else s)
            name = pol.replace('_', r'\_')
            lines.append(f'{label} & \\texttt{{{name}}} & ' + ' & '.join(cells) + r' \\')
        if k < len(MODELS) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', default='Article_journal_V1/tables')
    args = ap.parse_args()
    out = Path(args.out)
    for name, m in load(Path(args.root)).items():
        (out / f'tab_perclass_{name}_n5.tex').write_text(render(m))
        print(f'wrote {out / f"tab_perclass_{name}_n5.tex"}')


if __name__ == '__main__':
    main()
