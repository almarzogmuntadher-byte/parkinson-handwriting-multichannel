# pd_channels_vs_attention_experiment.py
# ==============================================================================
# آزمایش متمرکز: «آیا ترکیب کانال‌ها (MorphChannels/GradientChannels) با
# Multi-Scale Attention بهتر از هرکدام به‌تنهایی است؟» - روی هر چهار عمق
# ResNet (18/34/50/101)، ۵ سناریو در هر عمق:
#   1) ResNet<depth>                                    — بیسلاین (RGB خام)
#   2) ResNet<depth>_MorphChannels                       — فقط کانال‌های مورفولوژیک
#   3) ResNet<depth>_MorphChannelsMultiScaleAttention     — کانال‌های مورفولوژیک + MSA
#   4) ResNet<depth>_GradientChannels                    — فقط کانال‌های گرادیانی
#   5) ResNet<depth>_GradientChannelsMultiScaleAttention  — کانال‌های گرادیانی + MSA
# جمعاً ۴ × ۵ = ۲۰ مدل.
#
# این اسکریپت یک فایل مستقل جدید نیست - تمام معماری‌ها، Datasetها، حلقه‌ی
# آموزش/ارزیابی، ذخیره‌سازی checkpoint+meta.json و رسم نمودارها را
# مستقیماً از pd_model_zoo_and_innovations.py وارد می‌کند (import)، فقط
# یک MODEL_ZOO متمرکزتر (به‌جای همون ۳۱ مدل) و یک پوشه‌ی خروجی جدا
# تعریف می‌کند. یعنی این دو فایل باید کنار هم (در یک پوشه) باشند، و
# فقط چیزی که اینجا واقعاً تازه است، کلاس ChannelsMultiScaleAttentionResNet
# است (در خودِ pd_model_zoo_and_innovations.py اضافه شده).
#
# «آموزش و تست» طبق همون قرارداد پروژه: بدون K-Fold، یک تفکیک ساده‌ی
# Train/Val/Test، هر مدل ۵۰ ایپاک، ذخیره‌ی همه‌ی مدل‌ها + نمودار
# Loss/Accuracy + تصویر Confusion Matrix برای هرکدام، و در پایان یک
# جدول با فقط Accuracy/Precision/Recall/F1. برای تست بعدی روی یک
# دیتاست دیگر (خارجی)، همون pd_test_saved_models.py را با CKPT_DIR این
# اسکریپت اجرا کنید - اسم‌گذاری مدل‌ها طوری انتخاب شده که آن اسکریپت
# بدون هیچ تغییری آن‌ها را می‌شناسد.
# ==============================================================================

import os

import pd_model_zoo_and_innovations as trainmod

# ------------------------------ تنظیمات این آزمایش -----------------------------
DEPTHS = [18, 34, 50, 101]

trainmod.CSV_FILE = os.environ.get('PD_CSV', 'data/dataset.csv')   # در صورت نیاز به مسیر دیتاست خودتون عوض کنید
trainmod.OUT_DIR  = 'pd_channels_vs_attention_outputs'
trainmod.CKPT_DIR = os.path.join(trainmod.OUT_DIR, 'checkpoints')
trainmod.PLOTS_DIR = os.path.join(trainmod.OUT_DIR, 'plots')
for _d in (trainmod.OUT_DIR, trainmod.CKPT_DIR, trainmod.PLOTS_DIR):
    os.makedirs(_d, exist_ok=True)

# اگه می‌خواید تعداد ایپاک/بچ رو برای این آزمایش خاص عوض کنید (پیش‌فرض:
# همون ۵۰ ایپاک قرارداد پروژه)، همینجا override کنید، مثلاً:
# trainmod.EPOCHS = 50
# trainmod.BATCH = 32

MODEL_ZOO = []
for _depth in DEPTHS:
    MODEL_ZOO += [
        {'name': f'ResNet{_depth}', 'kind': 'rgb', 'channels': None,
         'builder': (lambda d=_depth: trainmod.build_resnet(d))},

        {'name': f'ResNet{_depth}_MorphChannels', 'kind': 'multichannel', 'channels': trainmod.MORPH_CHANNELS,
         'builder': (lambda d=_depth: trainmod.MorphChannelsResNet(len(trainmod.MORPH_CHANNELS), depth=d))},

        {'name': f'ResNet{_depth}_MorphChannelsMultiScaleAttention', 'kind': 'multichannel',
         'channels': trainmod.MORPH_CHANNELS,
         'builder': (lambda d=_depth: trainmod.ChannelsMultiScaleAttentionResNet(
             len(trainmod.MORPH_CHANNELS), depth=d))},

        {'name': f'ResNet{_depth}_GradientChannels', 'kind': 'multichannel', 'channels': trainmod.GRADIENT_CHANNELS,
         'builder': (lambda d=_depth: trainmod.MorphChannelsResNet(len(trainmod.GRADIENT_CHANNELS), depth=d))},

        {'name': f'ResNet{_depth}_GradientChannelsMultiScaleAttention', 'kind': 'multichannel',
         'channels': trainmod.GRADIENT_CHANNELS,
         'builder': (lambda d=_depth: trainmod.ChannelsMultiScaleAttentionResNet(
             len(trainmod.GRADIENT_CHANNELS), depth=d))},
    ]

trainmod.MODEL_ZOO = MODEL_ZOO


if __name__ == '__main__':
    trainmod.log_section(f'📋 این اجرا {len(MODEL_ZOO)} مدل را آموزش می‌دهد '
                          f'({len(DEPTHS)} عمق × 5 سناریو)')
    metrics_df = trainmod.run_comparison()
    best = metrics_df.iloc[0]
    print(f"\n🏆 بهترین مدل: {best['Model']}  (Test Accuracy={best['Test Accuracy']:.4f})")
