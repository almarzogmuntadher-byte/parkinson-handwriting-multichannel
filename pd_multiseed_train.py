# pd_multiseed_train.py
# ==============================================================================
# آموزش چندسیدی (multi-seed) مدل‌های pd_channels_vs_attention_experiment.py
# + ارزیابی هر مدل روی (۱) تست داخلی و (۲) دیتاست خارجی، و ذخیره‌ی «پیش‌بینی‌های
# خام» (احتمال هر نمونه). تحلیل آماری و نمودارها بعداً در
# pd_multiseed_analysis.py از روی همین پیش‌بینی‌ها ساخته می‌شود.
#
# این فایل باید کنار این سه فایل باشد:
#   pd_model_zoo_and_innovations.py
#   pd_channels_vs_attention_experiment.py
#
# نحوه‌ی اجرا:
#   python pd_multiseed_train.py                         # همه‌ی مدل‌ها × همه‌ی SEEDS
#   python pd_multiseed_train.py --seeds 29 101 202      # فقط چند seed
#   python pd_multiseed_train.py --depths 18 34          # فقط چند عمق
#   python pd_multiseed_train.py --models Morph          # فیلتر بر اساس بخشی از اسم
#   python pd_multiseed_train.py --epochs 50 --force     # دوباره‌آموزی حتی اگر خروجی هست
#
# اجرا resume-پذیر است: هر (seed, model) که پیش‌بینی خارجی‌اش ذخیره شده باشد
# دوباره آموزش داده نمی‌شود. پس می‌توانید seed جدید به SEEDS اضافه کنید و
# فقط همان‌ها اجرا می‌شوند.
# ==============================================================================

import os
import re
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split, GroupShuffleSplit

import pd_channels_vs_attention_experiment as exp      # MODEL_ZOO (۲۰ مدل) + مسیر دیتاست
import pd_model_zoo_and_innovations as trainmod         # معماری‌ها، Datasetها، حلقه‌ی آموزش

# ------------------------------ تنظیمات --------------------------------------
EXTERNAL_CSV       = os.environ.get('PD_EXTERNAL_CSV', 'data/external.csv')   # دیتاست خارجی (image_path, label)
OUT_ROOT           = 'pd_multiseed_outputs'
SEEDS              = [29, 101, 202, 303, 404]   # حداقل ۳؛ برای تست‌های جفتی معتبر ≥۵ توصیه می‌شود
INTERNAL_TEST_SIZE = 0.15    # ⚠️ در اسکریپت قبلی 0.01 بود → تست داخلی ~۱٪ داده و بی‌معنا
VAL_SIZE           = 0.15    # فقط برای انتخاب بهترین checkpoint
SUBJECT_COL        = 'subject'   # اگر CSV ستونی با شناسه‌ی فرد دارد اسمش را بگذارید (split گروهی)
INCLUDE_MSA_ONLY   = True    # ResNet<d>_MultiScaleAttention: لازم برای ادعای «ترکیب بهتر از هرکدام تنهاست»


# ------------------------------ ابزارها ---------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_zoo(depths=None, name_filters=None):
    zoo = list(exp.MODEL_ZOO)
    if INCLUDE_MSA_ONLY:
        for d in exp.DEPTHS:
            zoo.append({'name': f'ResNet{d}_MultiScaleAttention', 'kind': 'rgb', 'channels': None,
                        'builder': (lambda d=d: trainmod.MultiScaleAttentionResNet(depth=d))})
    if depths:
        zoo = [c for c in zoo if int(re.match(r'ResNet(\d+)', c['name']).group(1)) in depths]
    if name_filters:
        zoo = [c for c in zoo if any(f in c['name'] for f in name_filters)]
    return zoo


def make_splits(df, seed):
    """Train/Val/Test داخلی. اگر ستون subject هست، split گروهی (بدون نشت بین افراد)."""
    if SUBJECT_COL in df.columns:
        g1 = GroupShuffleSplit(n_splits=1, test_size=INTERNAL_TEST_SIZE, random_state=seed)
        pool_idx, test_idx = next(g1.split(df, df['label'], groups=df[SUBJECT_COL]))
        pool, test = df.iloc[pool_idx], df.iloc[test_idx]
        g2 = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=seed)
        tr_idx, va_idx = next(g2.split(pool, pool['label'], groups=pool[SUBJECT_COL]))
        train, val = pool.iloc[tr_idx], pool.iloc[va_idx]
    else:
        pool, test = train_test_split(df, test_size=INTERNAL_TEST_SIZE, stratify=df['label'], random_state=seed)
        train, val = train_test_split(pool, test_size=VAL_SIZE, stratify=pool['label'], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


@torch.no_grad()
def predict(model, loader, subject_map=None):
    model.eval()
    paths, labs, probs = [], [], []
    for x, y, p in loader:
        out = model(x.to(trainmod.device))
        probs += F.softmax(out, dim=1)[:, 1].cpu().tolist()
        labs += y.tolist()
        paths += list(p)
    d = pd.DataFrame({'path': paths, 'label': labs, 'prob': probs})
    if subject_map is not None:
        d['subject'] = d['path'].map(subject_map)
    return d


def acc_of(d, thr=0.5):
    return float(((d['prob'] >= thr).astype(int) == d['label']).mean())


# ------------------------------ اجرای اصلی ------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--depths', type=int, nargs='+', default=None)
    ap.add_argument('--models', nargs='+', default=None, help='فیلتر بر اساس بخشی از اسم مدل')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.epochs:
        trainmod.EPOCHS = args.epochs

    df = pd.read_csv(trainmod.CSV_FILE)
    ext_df = pd.read_csv(EXTERNAL_CSV)
    trainmod.log_dataset_overview(df)
    print(f'\n[external] {len(ext_df)} نمونه | Patient={int((ext_df.label == 1).sum())} '
          f'Healthy={int((ext_df.label == 0).sum())}')
    if SUBJECT_COL not in df.columns:
        print(f'⚠️ ستون "{SUBJECT_COL}" در CSV نیست → split در سطح تصویر است. اگر هر فرد چند تصویر دارد، '
              f'نشت داده رخ می‌دهد (علت محتمل Accuracy=1.0 تست داخلی). یک ستون شناسه‌ی فرد اضافه کنید.')
    subject_map = dict(zip(ext_df['image_path'], ext_df[SUBJECT_COL])) if SUBJECT_COL in ext_df.columns else None

    zoo = build_zoo(args.depths, args.models)
    total = len(zoo) * len(args.seeds)
    print(f'\n📋 {len(zoo)} مدل × {len(args.seeds)} seed = {total} آموزش (هرکدام {trainmod.EPOCHS} ایپاک)')

    os.makedirs(OUT_ROOT, exist_ok=True)
    log_rows, done, t_start = [], 0, time.time()

    for seed in args.seeds:
        sdir = os.path.join(OUT_ROOT, f'seed_{seed}')
        ckpt_dir = os.path.join(sdir, 'checkpoints')
        plots_dir = os.path.join(sdir, 'plots')
        pred_dir = os.path.join(sdir, 'predictions')
        hist_dir = os.path.join(sdir, 'history')
        for d in (ckpt_dir, plots_dir, pred_dir, hist_dir):
            os.makedirs(d, exist_ok=True)
        # توابع رسم/ذخیره‌ی trainmod از این globalها می‌خوانند
        trainmod.CKPT_DIR, trainmod.PLOTS_DIR, trainmod.SEED = ckpt_dir, plots_dir, seed

        train_df, val_df, test_df = make_splits(df, seed)
        trainmod.log_split_table(train_df, val_df, test_df)
        for nm, d in (('train', train_df), ('val', val_df), ('test', test_df)):
            d.to_csv(os.path.join(sdir, f'split_{nm}.csv'), index=False)

        for cfg in zoo:
            name, kind, chans = cfg['name'], cfg['kind'], cfg['channels']
            ext_pred_path = os.path.join(pred_dir, f'{name}_external.csv')
            if os.path.exists(ext_pred_path) and not args.force:
                print(f'⏭️  seed={seed} {name}: موجود است - رد شد')
                done += 1
                continue

            trainmod.log_section(f'🚀 seed={seed} | {name}  ({done + 1}/{total})')
            t0 = time.time()
            set_seed(seed)   # init و ترتیب shuffle/augmentation برای هر (seed, مدل) قابل تکرار

            train_loader, val_loader, test_loader = trainmod.make_loaders(kind, chans, train_df, val_df, test_df)
            _, _, ext_loader = trainmod.make_loaders(kind, chans, train_df, val_df, ext_df)

            model = cfg['builder']().to(trainmod.device)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            model, history = trainmod.train_model(model, train_loader, val_loader,
                                                  trainmod.EPOCHS, trainmod.LR_MAX, name)

            int_pred = predict(model, test_loader)
            ext_pred = predict(model, ext_loader, subject_map)
            int_pred.to_csv(os.path.join(pred_dir, f'{name}_internal.csv'), index=False)
            ext_pred.to_csv(ext_pred_path, index=False)

            torch.save(model.state_dict(), os.path.join(ckpt_dir, f'{name}.pth'))
            meta = {'name': name, 'kind': kind, 'channels': chans, 'seed': seed,
                    'img_size': trainmod.IMG_SIZE, 'epochs': trainmod.EPOCHS,
                    'internal_test_acc': round(acc_of(int_pred), 4),
                    'external_acc': round(acc_of(ext_pred), 4)}
            with open(os.path.join(ckpt_dir, f'{name}_meta.json'), 'w', encoding='utf-8') as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            with open(os.path.join(hist_dir, f'{name}.json'), 'w', encoding='utf-8') as f:
                json.dump(history, f)

            # نمودارهای هر مدل (Loss/Acc + Confusion Matrix تست داخلی)
            trainmod.plot_learning_curves(history, name)
            trainmod.plot_confusion(int_pred['label'].tolist(),
                                    (int_pred['prob'] >= 0.5).astype(int).tolist(), name)

            minutes = (time.time() - t0) / 60
            done += 1
            elapsed = (time.time() - t_start) / 60
            remaining = (total - done) * elapsed / max(done, 1)
            print(f'  ✅ internal acc={meta["internal_test_acc"]:.4f} | external acc={meta["external_acc"]:.4f} '
                  f'| {minutes:.1f} دقیقه | زمان باقی‌مانده تقریبی: {remaining:.0f} دقیقه')

            log_rows.append({'seed': seed, 'model': name, 'params_M': round(n_params, 3),
                             'minutes': round(minutes, 2), 'best_val_acc': max(history['val_acc']),
                             'internal_acc': meta['internal_test_acc'], 'external_acc': meta['external_acc']})
            pd.DataFrame(log_rows).to_csv(os.path.join(OUT_ROOT, f'run_log_{int(t_start)}.csv'), index=False)

            del model
            torch.cuda.empty_cache()

    print('\n✅ آموزش تمام شد. حالا اجرا کنید: python pd_multiseed_analysis.py')


if __name__ == '__main__':
    main()
