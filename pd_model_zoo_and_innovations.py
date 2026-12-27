# pd_model_zoo_and_innovations.py
# ==============================================================================
# تشخیص بیماری پارکینسون از روی داده‌ی دست‌خط
# فاز ۱) مقایسه‌ی بک‌بون‌های استاندارد: VGG16، ResNet با عمق‌های مختلف
#         (18/34/50/101)، EfficientNet-B0، MobileNetV3-Large — همه با
#         ورودی RGB خام. هر ResNet<depth> ساده‌ی این فاز، baseline گروه
#         نوآوری‌های همون عمق در فاز ۲ محسوب می‌شود (دوباره train نمی‌شود).
# فاز ۲) نوآوری‌ها - روی هر سه عمق ResNet18، ResNet50 و ResNet101 تکرار
#         شده (نه فقط ResNet18). این فاز الان کل منطق
#         pd_resnet_multichannel_ablation.py رو هم داخل خودش داره، تا
#         همه‌چی با هم و در یک اجرا تست بشه:
#           - ResNet<depth>_MorphChannels          : کانال‌های مورفولوژیک به‌جای RGB
#             (raw/morph_gradient/tophat/blackhat/dist/skeleton)
#           - ResNet<depth>_GradientChannels       : همون ایده با یک فلسفه‌ی
#             فیچر متفاوت (raw/sobel/laplacian/dist/skeleton/localstd) - مجموعه‌ی
#             کانال اصلیِ pd_resnet_multichannel_ablation.py
#           - ResNet<depth>_MorphChannelsFusion    : MorphChannels + ماژول
#             ChannelAttentionFusion روی خودِ کانال‌های ورودی (قبل از conv1)
#           - ResNet<depth>_GradientChannelsFusion : GradientChannels + همون
#             ماژول Fusion - این دو مورد دقیقاً معادل حالت use_fusion=True
#             اسکریپت قبلی‌ان
#           - ResNet<depth>_Attention              : SE-Block بعد از هر Stage
#             (روی فیچرمپ داخلی، نه ورودی - نوآوری معماری جداست)
#           - ResNet<depth>_MultiScaleAttention    : ماژول توجه چندمقیاسی (MS-CAM،
#             ترکیب شاخه‌ی global + local) بعد از هر Stage
#           - ResNet<depth>_Inception              : بلوک Inception-Residual بین layer2/layer3
#           - ResNet<depth>_Proposed_Combined      : MorphChannels + SE-Attention
#             + Inception با هم (بونوس - اگر لازم نیست، از حلقه‌ی
#             INNOVATION_DEPTHS/MODEL_ZOO حذفش کنید)
#         کلاس‌های نوآوری (MorphChannelsResNet / ChannelFusionResNet /
#         AttentionResNet / MultiScaleAttentionResNet / InceptionResNet /
#         ProposedResNet) همگی با پارامتر depth روی هر عمقی از ResNet کار
#         می‌کنند - برای Bottleneck (50/101) به‌جای BasicBlock (18/34)،
#         تعداد کانال هر Stage به‌طور خودکار از get_resnet_stage_channels
#         خونده می‌شه (256/512/1024/2048 به‌جای 64/128/256/512).
#
# طبق خواسته‌ی شما نسبت به نسخه‌های قبلی:
#   - هیچ K-Fold / Cross-Validation‌ای نیست؛ فقط یک تفکیک ساده‌ی
#     Train/Val/Test (Val صرفاً برای انتخاب بهترین epoch/checkpoint است).
#     توجه: سناریوهای Leave-One-Channel-Out که در
#     pd_resnet_multichannel_ablation.py بودن عمداً منتقل نشدن، چون اون
#     فایل با K-Fold طراحی شده بود و شما گفتید دیگه K-Fold نمی‌خواید؛
#     اگه همون تحلیل Leave-One-Channel-Out رو (بدون K-Fold، با همین
#     framework ساده) هم می‌خواید، بگید تا اضافه‌شون کنم.
#   - هیچ تست آماری (CI، t-test و ...) نیست.
#   - همه‌ی مدل‌ها دقیقاً ۵۰ ایپاک آموزش می‌بینند.
#   - همه‌ی مدل‌ها ذخیره می‌شوند (state_dict + یک فایل meta.json برای اینکه
#     بعداً بدانید هر checkpoint با کدام معماری/کانال‌ها ساخته شده) - با
#     pd_test_saved_models.py می‌تونید بعداً روی داده‌ی دیگه تستشون کنید.
#   - برای هر مدل: نمودار Loss/Accuracy (train+val در طول epoch ها) و
#     تصویر Confusion Matrix ذخیره می‌شود.
#   - در انتها فقط یک جدول با Accuracy/Precision/Recall/F1 برای همه‌ی
#     مدل‌ها (فاز۱ + فاز۲ با هم) چاپ و ذخیره می‌شود.
#
# ⚠️ دو نکته‌ی صادقانه‌ی کوتاه:
#   ۱) چون K-Fold حذف شده، هر عدد در جدول نهایی حاصل یک split/seed ثابت
#      است، نه میانگین چند اجرا؛ با دیتاست بزرگ‌تری که جمع کردید این
#      نگرانی کمتر می‌شود، ولی اگر دو مدل خیلی نزدیک هم بودند بهتر است
#      قبل از نتیجه‌گیری قطعی در مقاله یک‌بار با seed دیگر هم چک کنید.
#   ۲) الان MODEL_ZOO حدود ۳۱ مدل دارد (۷ بک‌بون فاز۱ + ۸ نوآوری × ۳ عمق)
#      و همه ۵۰ ایپاک آموزش می‌بینند - از نظر محاسباتی خیلی سنگین شده،
#      مخصوصاً مدل‌های مبتنی بر ResNet101 (که الان ۴ تاشونه). اگه فاز ۱ رو
#      قبلاً جداگانه اجرا کردید، می‌تونید همون ۷ خط اول MODEL_ZOO رو کامنت
#      کنید؛ همچنین می‌تونید از INNOVATION_DEPTHS فقط [18] یا [18, 50] رو
#      نگه دارید، یا هر کدوم از ۸ خط داخل حلقه رو که لازم ندارید حذف کنید.
# ==============================================================================

import os
import cv2
import json
import copy
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              precision_recall_fscore_support, confusion_matrix,
                              classification_report, ConfusionMatrixDisplay)

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

# ------------------------------ هایپرپارامترها --------------------------------
CSV_FILE          = os.environ.get('PD_CSV', 'data/dataset.csv')   # ستون‌های لازم: image_path, label (0=Healthy, 1=Patient)
IMG_SIZE          = 224
BATCH             = 32
EPOCHS            = 50
LR_MAX            = 1e-3
TEST_SIZE         = 0.01
VAL_SIZE          = 0.15     # از باقی‌مانده‌ی train جدا می‌شود، فقط برای انتخاب بهترین checkpoint
F_ALPHA, F_GAMMA  = 0.25, 2
SEED              = 29
OUT_DIR           = 'pd_channels_vs_attention_outputs'
CKPT_DIR          = os.path.join(OUT_DIR, 'checkpoints')
PLOTS_DIR         = os.path.join(OUT_DIR, 'plots')
LABEL_NAMES       = {0: 'Healthy', 1: 'Patient'}

for d in (OUT_DIR, CKPT_DIR, PLOTS_DIR):
    os.makedirs(d, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ============================== لاگ‌گیری ========================================
def log_section(title):
    print('\n' + '=' * 78)
    print(f'🔹 {title}')
    print('=' * 78)


def print_table(df):
    if HAS_TABULATE:
        print(tabulate(df, headers='keys', tablefmt='fancy_grid', showindex=False))
    else:
        print(df.to_string(index=False))


def log_dataset_overview(df):
    log_section('📁 خلاصه‌ی کلی دیتاست')
    total = len(df)
    print(f'تعداد کل نمونه‌ها : {total}')
    counts = df['label'].value_counts().reindex([0, 1], fill_value=0)
    for lbl, cnt in counts.items():
        print(f'  - {LABEL_NAMES.get(lbl, str(lbl)):10s} (label={lbl}) : {cnt:5d}   ({100*cnt/total:5.1f}%)')


def log_split_table(train_df, val_df, test_df):
    log_section('🔀 تفکیک Train / Val / Test')
    rows = []
    for name, d in [('Train', train_df), ('Val (انتخاب بهترین checkpoint)', val_df), ('Held-out Test', test_df)]:
        counts = d['label'].value_counts().reindex([0, 1], fill_value=0)
        rows.append({'Split': name, 'Total': len(d),
                      'Healthy (0)': int(counts.get(0, 0)), 'Patient (1)': int(counts.get(1, 0))})
    print_table(pd.DataFrame(rows))


# ============================ کانال‌های مورفولوژیک ================================
def _norm01(x):
    return cv2.normalize(x, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)


def ch_raw(gray):
    """کانال پایه: خود تصویر خام (مرجع)."""
    return gray.astype(np.float32) / 255.0


def ch_morph_gradient(gray):
    """گرادیان مورفولوژیک (Dilation - Erosion): مرز استروک را با عملگر
    مورفولوژیک (نه مشتق‌گیری) برجسته می‌کند."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    return _norm01(grad)


def ch_tophat(gray):
    """Top-Hat = Image - Opening: جزئیات روشنِ کوچک‌تر از kernel را
    برجسته می‌کند (نویز/جزئیات ریز جوهر)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return _norm01(th)


def ch_blackhat(gray):
    """Black-Hat = Closing - Image: شکاف‌ها/جزئیات تیره‌ی کوچک داخل
    استروک را برجسته می‌کند."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return _norm01(bh)


def ch_distance_transform(gray):
    """Distance Transform روی جوهر باینری‌شده: نقشه‌ی ضخامت استروک.
    فرض: جوهر تیره روی زمینه‌ی روشن است."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return _norm01(dist)


def _morphological_skeleton(binary):
    img = binary.copy()
    skel = np.zeros_like(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    guard = 0
    while guard < 200:
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        guard += 1
        if cv2.countNonZero(img) == 0:
            break
    return skel


def ch_skeleton(gray):
    """اسکلت مورفولوژیک استروک: مسیر قلم مستقل از ضخامت."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    skel = _morphological_skeleton(binary)
    return skel.astype(np.float32) / 255.0


# --- کانال‌های گرادیان/بافتی (پورت‌شده از pd_resnet_multichannel_ablation.py) -
# برخلاف کانال‌های بالا که صرفاً مورفولوژیک‌اند، این‌ها مبتنی بر
# مشتق‌گیری (Sobel/Laplacian) و آمار محلی (انحراف‌معیار) هستند - یک
# فلسفه‌ی مهندسی-فیچر جایگزین برای مقایسه با MORPH_CHANNELS.
def ch_sobel(gray):
    """اندازه‌ی گرادیان (Sobel): مرزهای استروک را برجسته می‌کند."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return _norm01(mag)


def ch_laplacian(gray):
    """لاپلاسین (مشتق مرتبه‌ی دوم): نوسانات فرکانس‌بالا/ریزلرزش."""
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return _norm01(lap)


def ch_local_std(gray, k=9):
    """انحراف‌معیار محلی (بافت): ناهمواری موضعی مرز استروک."""
    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, -1, (k, k))
    sq_mean = cv2.boxFilter(gray_f ** 2, -1, (k, k))
    var = np.maximum(sq_mean - mean ** 2, 0)
    std = np.sqrt(var)
    return _norm01(std)


CHANNEL_FUNCS = {
    'raw':            ch_raw,
    'morph_gradient': ch_morph_gradient,
    'tophat':         ch_tophat,
    'blackhat':       ch_blackhat,
    'dist':           ch_distance_transform,
    'skeleton':       ch_skeleton,
    'sobel':          ch_sobel,
    'laplacian':      ch_laplacian,
    'localstd':       ch_local_std,
}
MORPH_CHANNELS    = ['raw', 'morph_gradient', 'tophat', 'blackhat', 'dist', 'skeleton']
GRADIENT_CHANNELS = ['raw', 'sobel', 'laplacian', 'dist', 'skeleton', 'localstd']


def augment_gray(gray):
    """augmentation هندسی روی تصویر خام قبل از استخراج کانال‌ها، تا همه‌ی
    کانال‌های مشتق‌شده دقیقاً geometry یکسانی داشته باشند."""
    h, w = gray.shape
    angle = random.uniform(-10, 10)
    scale = random.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += random.uniform(-0.05, 0.05) * w
    M[1, 2] += random.uniform(-0.05, 0.05) * h
    gray = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.3:
        gray = cv2.flip(gray, 1)
    if random.random() < 0.3:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


# =================================== Datasets ===================================
RGB_AUGS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomAffine(10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.ToTensor(),
])


class RGBDataset(Dataset):
    """برای بک‌بون‌های استاندارد (VGG/ResNet/EfficientNet/MobileNet) و
    نوآوری‌های Attention/Inception که ورودی‌شان همان RGB معمولی است."""

    def __init__(self, df, train=False):
        self.df = df.reset_index(drop=True)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.loc[idx, 'image_path']
        label = int(self.df.loc[idx, 'label'])
        bgr = cv2.imread(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        x = RGB_AUGS(rgb).float() if self.train else torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.
        for c in range(3):
            x[c] = (x[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        return x, label, path


class MultiChannelHandwritingDataset(Dataset):
    """برای نوآوری‌های چندکاناله (MorphChannels و Proposed_Combined)."""

    def __init__(self, df, channel_list, train=False):
        self.df = df.reset_index(drop=True)
        self.channel_list = channel_list
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.loc[idx, 'image_path']
        label = int(self.df.loc[idx, 'label'])
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        if self.train:
            gray = augment_gray(gray)
        chans = [CHANNEL_FUNCS[name](gray) for name in self.channel_list]
        x = np.stack(chans, axis=0)
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x).float(), label, path


def make_loaders(kind, channel_list, train_df, val_df, test_df):
    if kind == 'rgb':
        train_ds = RGBDataset(train_df, train=True)
        val_ds   = RGBDataset(val_df, train=False)
        test_ds  = RGBDataset(test_df, train=False)
    else:
        train_ds = MultiChannelHandwritingDataset(train_df, channel_list, train=True)
        val_ds   = MultiChannelHandwritingDataset(val_df, channel_list, train=False)
        test_ds  = MultiChannelHandwritingDataset(test_df, channel_list, train=False)
    return (DataLoader(train_ds, batch_size=BATCH, shuffle=True),
            DataLoader(val_ds, batch_size=BATCH),
            DataLoader(test_ds, batch_size=BATCH))


# ============================ بک‌بون‌های استاندارد (فاز ۱) =========================
def build_vgg16(num_classes=2):
    m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    return m


RESNET_CTORS = {
    18:  (models.resnet18,  models.ResNet18_Weights.IMAGENET1K_V1),
    34:  (models.resnet34,  models.ResNet34_Weights.IMAGENET1K_V1),
    50:  (models.resnet50,  models.ResNet50_Weights.IMAGENET1K_V1),
    101: (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V1),
    152: (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V1),
}


def get_resnet_stage_channels(depth):
    """کانال خروجی هر Stage (layer1..layer4): BasicBlock (عمق 18/34) ->
    64/128/256/512 ، Bottleneck (عمق 50/101/152، ضریب انبساط 4) ->
    256/512/1024/2048. برای پارامتری‌کردن SEBlock ها و نقطه‌ی درج بلوک
    Inception روی هر عمقی از ResNet لازم است."""
    return (64, 128, 256, 512) if depth in (18, 34) else (256, 512, 1024, 2048)


def build_resnet(depth, num_classes=2):
    ctor, weights = RESNET_CTORS[depth]
    m = ctor(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_efficientnet_b0(num_classes=2):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def build_mobilenet_v3(num_classes=2):
    m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


# ==================== ماژول‌های نوآوری برای ResNet18 (فاز ۲) ========================
def adapt_resnet_conv1(resnet, in_channels):
    """لایه‌ی conv1 پیش‌آموزش‌دیده (3 کانال RGB) را به in_channels دلخواه
    گسترش می‌دهد: وزن‌ها روی بُعد کانال میانگین‌گیری و تکرار می‌شوند
    (به‌جای random init) تا دانش ImageNet تا حد امکان حفظ شود."""
    old_conv = resnet.conv1
    with torch.no_grad():
        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
        new_w = mean_w.repeat(1, in_channels, 1, 1) * (3.0 / in_channels)
    new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                          kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                          padding=old_conv.padding, bias=(old_conv.bias is not None))
    new_conv.weight.data.copy_(new_w)
    if old_conv.bias is not None:
        new_conv.bias.data.copy_(old_conv.bias.data)
    resnet.conv1 = new_conv
    return resnet


class MorphChannelsResNet(nn.Module):
    """نوآوری ۱ - MorphChannels: فقط تغییر ورودی ResNet از RGB به
    کانال‌های مورفولوژیک (بدون هیچ ماژول اضافه‌ی دیگر). با پارامتر depth
    روی هر عمقی از ResNet قابل‌اجراست (پیش‌فرض 18). ساختار داخلی
    (self.backbone) عوض نشده، پس checkpoint‌های قبلی (که با کلاس
    PDMultiChannelResNet ذخیره شده بودن) بدون مشکل با این کلاس لود می‌شن."""

    def __init__(self, in_channels, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        backbone = ctor(weights=weights)
        backbone = adapt_resnet_conv1(backbone, in_channels)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)


class ChannelAttentionFusion(nn.Module):
    """توجه به کانال‌های ورودی (پورت‌شده از pd_resnet_multichannel_ablation.py،
    همون ماژول Fusion): برخلاف SEBlock2d/MultiScaleAttention2d پایین‌تر که
    روی فیچرمپ‌های *داخلی* شبکه (خروجی هر Stage) عمل می‌کنند، این ماژول
    مستقیماً روی کانال‌های *ورودی* (قبل از conv1) یک وزن یادگرفته‌شده
    می‌دهد - یعنی برخلاف Attention/MultiScaleAttention، این یکی واقعاً
    زیرمجموعه‌ی «ارتقای ورودی چندکاناله» محسوب می‌شود، نه یک نوآوری
    معماری جدا."""

    def __init__(self, n_channels, reduction=2):
        super().__init__()
        hidden = max(n_channels // reduction, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(n_channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_channels), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ChannelFusionResNet(nn.Module):
    """نوآوری - ChannelFusion: MorphChannelsResNet + ChannelAttentionFusion
    روی همون کانال‌های ورودی (دقیقاً همون آزمایشی که در
    pd_resnet_multichannel_ablation.py با پرچم use_fusion بررسی می‌شد).
    با in_channels متفاوت هم روی MORPH_CHANNELS و هم GRADIENT_CHANNELS
    قابل استفاده است."""

    def __init__(self, in_channels, depth=18, num_classes=2):
        super().__init__()
        self.fusion = ChannelAttentionFusion(in_channels)
        ctor, weights = RESNET_CTORS[depth]
        backbone = ctor(weights=weights)
        backbone = adapt_resnet_conv1(backbone, in_channels)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone

    def forward(self, x):
        x = self.fusion(x)
        return self.backbone(x)


class SEBlock2d(nn.Module):
    """Squeeze-and-Excitation: به هر کانال فیچرمپ یک وزن یادگرفته‌شده
    (وابسته به محتوای همان نمونه) می‌دهد."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class MultiScaleAttention2d(nn.Module):
    """توجه چندمقیاسی به کانال (MS-CAM؛ الهام‌گرفته از AFF - Attentional
    Feature Fusion, Dai et al. 2021). برخلاف SEBlock2d که فقط یک context
    سراسری (یک GAP روی کل فیچرمپ) می‌بینه، اینجا دو شاخه‌ی موازی با هم
    جمع می‌شن:
      - شاخه‌ی Global: GAP سراسری -> 1x1 conv -> 1x1 conv (دقیقاً مثل SE
        معمولی) - context کل تصویر را می‌بیند (مقیاس درشت).
      - شاخه‌ی Local: همون conv1x1 ها ولی بدون هیچ pooling‌ای، مستقیم
        روی نقشه‌ی ویژگی با وضوح کامل - الگوهای موضعی/پیکسلی را حفظ
        می‌کند (مقیاس ریز).
    جمع دو شاخه + Sigmoid یک نقشه‌ی وزن تولید می‌کند که هم مقیاس سراسری و
    هم مقیاس محلی رو هم‌زمان لحاظ کرده - از این‌رو «چندمقیاسی»."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)

        # توجه: عمداً بدون BatchNorm - چون شاخه‌ی global بعد از GAP به
        # فیچرمپ 1x1 می‌رسد و BatchNorm2d روی ورودی (N,C,1,1) هر وقت یک
        # mini-batch به‌طور تصادفی به اندازه‌ی 1 برسد (مثلاً آخرین batch
        # ناقص یک epoch) خطای «Expected more than 1 value per channel»
        # می‌دهد. حذف BN دقیقاً هم‌سو با طراحی SEBlock2d بالاست که از
        # ابتدا بدون BN و پایدار بود.
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1))

        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1))

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        g = self.global_branch(x)   # (B, C, 1, 1) - روی H,W broadcast می‌شود
        l = self.local_branch(x)    # (B, C, H, W)
        w = self.sigmoid(g + l)
        return x * w


class AttentionResNet(nn.Module):
    """نوآوری ۲ - Attention: یک SE-Block بعد از هر Stage (layer1..layer4)
    اضافه شده - نسخه‌ی ساده و رایج SE-ResNet. ورودی همچنان RGB است. با
    پارامتر depth روی هر عمقی از ResNet قابل‌اجراست (پیش‌فرض 18)."""

    def __init__(self, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        base = ctor(weights=weights)
        ch1, ch2, ch3, ch4 = get_resnet_stage_channels(depth)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.se1 = base.layer1, SEBlock2d(ch1)
        self.layer2, self.se2 = base.layer2, SEBlock2d(ch2)
        self.layer3, self.se3 = base.layer3, SEBlock2d(ch3)
        self.layer4, self.se4 = base.layer4, SEBlock2d(ch4)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(ch4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.se1(self.layer1(x))
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class MultiScaleAttentionResNet(nn.Module):
    """نوآوری Multi-Scale Attention: دقیقاً مثل AttentionResNet (یک ماژول
    توجه بعد از هر Stage) ولی به‌جای SEBlock2d معمولی از MultiScaleAttention2d
    استفاده می‌کند - یعنی هر Stage هم‌زمان context سراسری و جزئیات محلی
    را در وزن‌دهی کانال لحاظ می‌کند. با پارامتر depth روی هر عمقی از
    ResNet قابل‌اجراست (پیش‌فرض 18)."""

    def __init__(self, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        base = ctor(weights=weights)
        ch1, ch2, ch3, ch4 = get_resnet_stage_channels(depth)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.msa1 = base.layer1, MultiScaleAttention2d(ch1)
        self.layer2, self.msa2 = base.layer2, MultiScaleAttention2d(ch2)
        self.layer3, self.msa3 = base.layer3, MultiScaleAttention2d(ch3)
        self.layer4, self.msa4 = base.layer4, MultiScaleAttention2d(ch4)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(ch4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.msa1(self.layer1(x))
        x = self.msa2(self.layer2(x))
        x = self.msa3(self.layer3(x))
        x = self.msa4(self.layer4(x))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class ChannelsMultiScaleAttentionResNet(nn.Module):
    """ترکیب ورودی چندکاناله (MorphChannels یا GradientChannels - از طریق
    conv1 اقتباس‌یافته) + Multi-Scale Attention بعد از هر Stage - بدون
    Inception و بدون ChannelAttentionFusion (که آن دو در ProposedResNet
    و ChannelFusionResNet هستند). این کلاس مخصوص آزمایش مستقیمِ «آیا
    ترکیب دو نوآوری که هرکدام جدا عملکرد خوبی روی دیتاست خارجی داشتند
    (کانال‌ها + Multi-Scale Attention) بهتر از هرکدام به‌تنهایی است؟» با
    پارامتر depth روی هر عمقی از ResNet قابل‌اجراست (پیش‌فرض 18)."""

    def __init__(self, in_channels, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        base = ctor(weights=weights)
        base = adapt_resnet_conv1(base, in_channels)
        ch1, ch2, ch3, ch4 = get_resnet_stage_channels(depth)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.msa1 = base.layer1, MultiScaleAttention2d(ch1)
        self.layer2, self.msa2 = base.layer2, MultiScaleAttention2d(ch2)
        self.layer3, self.msa3 = base.layer3, MultiScaleAttention2d(ch3)
        self.layer4, self.msa4 = base.layer4, MultiScaleAttention2d(ch4)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(ch4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.msa1(self.layer1(x))
        x = self.msa2(self.layer2(x))
        x = self.msa3(self.layer3(x))
        x = self.msa4(self.layer4(x))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class InceptionResidualBlock(nn.Module):
    """۴ شاخه‌ی موازی inception-style (1x1 / 3x3-dw / دو 3x3-dw پیاپی~5x5 /
    pool+1x1) که concat و با ورودی جمع (residual) می‌شوند. branch_ch =
    in_ch//4 انتخاب شده تا خروجی دقیقاً هم‌ابعاد ورودی بماند و بتوان این
    بلوک را بین لایه‌های استاندارد ResNet جای‌گذاری کرد بدون هیچ تغییری
    در لایه‌های بعدی."""

    def __init__(self, in_ch):
        super().__init__()
        branch_ch = max(in_ch // 4, 8)
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False), nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False), nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True),
            DepthwiseSeparableConv(branch_ch, branch_ch, 3, padding=1))
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False), nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True),
            DepthwiseSeparableConv(branch_ch, branch_ch, 3, padding=1),
            DepthwiseSeparableConv(branch_ch, branch_ch, 3, padding=1))
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False), nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))
        concat_ch = branch_ch * 4
        self.proj = nn.Conv2d(in_ch, concat_ch, 1, bias=False) if in_ch != concat_ch else nn.Identity()
        self.bn_out = nn.BatchNorm2d(concat_ch)
        self.relu_out = nn.ReLU(inplace=True)
        self.out_channels = concat_ch

    def forward(self, x):
        b1, b2, b3, b4 = self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)
        out = torch.cat([b1, b2, b3, b4], dim=1)
        out = out + self.proj(x)
        return self.relu_out(self.bn_out(out))


class InceptionResNet(nn.Module):
    """نوآوری ۳ - Inception: یک بلوک Inception-Residual بین layer2 و
    layer3 اضافه شده - میدان دیدهای موازی را به مسیر استاندارد ResNet
    اضافه می‌کند بدون تغییر ابعاد کانال. ورودی همچنان RGB است. با پارامتر
    depth روی هر عمقی از ResNet قابل‌اجراست (پیش‌فرض 18) - تعداد کانال
    نقطه‌ی درج به‌صورت خودکار از روی عمق تعیین می‌شود (128 برای BasicBlock،
    512 برای Bottleneck)."""

    def __init__(self, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        base = ctor(weights=weights)
        _, ch2, _, ch4 = get_resnet_stage_channels(depth)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.inception = InceptionResidualBlock(ch2)
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.fc = nn.Linear(ch4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.inception(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class ProposedResNet(nn.Module):
    """بونوس - Proposed_Combined: هر سه نوآوری با هم (ورودی چندکاناله‌ی
    مورفولوژیک + SE-Block بعد از هر Stage + بلوک Inception-Residual). با
    پارامتر depth روی هر عمقی از ResNet قابل‌اجراست (پیش‌فرض 18)."""

    def __init__(self, in_channels, depth=18, num_classes=2):
        super().__init__()
        ctor, weights = RESNET_CTORS[depth]
        base = ctor(weights=weights)
        base = adapt_resnet_conv1(base, in_channels)
        ch1, ch2, ch3, ch4 = get_resnet_stage_channels(depth)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.se1 = base.layer1, SEBlock2d(ch1)
        self.layer2, self.se2 = base.layer2, SEBlock2d(ch2)
        self.inception = InceptionResidualBlock(ch2)
        self.layer3, self.se3 = base.layer3, SEBlock2d(ch3)
        self.layer4, self.se4 = base.layer4, SEBlock2d(ch4)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(ch4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.se1(self.layer1(x))
        x = self.se2(self.layer2(x))
        x = self.inception(x)
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma):
        super().__init__()
        self.a, self.g = alpha, gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.a * ((1 - pt) ** self.g) * ce).mean()


# ============================== آموزش/ارزیابی ژنریک ==============================
def quick_eval(model, loader, criterion):
    model.eval()
    loss_sum, corr, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * y.size(0)
            corr += (out.argmax(1) == y).sum().item()
            n += y.size(0)
    return loss_sum / max(n, 1), corr / max(n, 1)


def train_model(model, train_loader, val_loader, epochs, lr_max, name):
    criterion = FocalLoss(F_ALPHA, F_GAMMA)
    optimizer = optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr_max, steps_per_epoch=max(len(train_loader), 1), epochs=epochs)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc, best_state = 0.0, copy.deepcopy(model.state_dict())
    log_every = max(1, epochs // 10)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_corr, n = 0.0, 0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward(); optimizer.step(); scheduler.step()
            tr_loss += loss.item() * y.size(0)
            tr_corr += (out.argmax(1) == y).sum().item()
            n += y.size(0)
        tr_loss /= max(n, 1); tr_acc = tr_corr / max(n, 1)

        val_loss, val_acc = quick_eval(model, val_loader, criterion)
        history['train_loss'].append(tr_loss); history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)

        if val_acc >= best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f'    [{name}] Epoch {epoch:03d}/{epochs} | '
                  f'TrainLoss {tr_loss:.4f} TrainAcc {tr_acc:.4f} | '
                  f'ValLoss {val_loss:.4f} ValAcc {val_acc:.4f}')

    model.load_state_dict(best_state)
    return model, history


def evaluate_model(model, loader):
    model.eval()
    preds, labs, probs = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            out = model(x.to(device))
            p = F.softmax(out, dim=1)[:, 1].cpu().tolist()
            preds += out.argmax(1).cpu().tolist()
            labs += y.tolist()
            probs += p
    acc = accuracy_score(labs, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labs, preds, average='binary', zero_division=0)
    try:
        auc = roc_auc_score(labs, probs)
    except ValueError:
        auc = float('nan')
    return acc, auc, prec, rec, f1, preds, labs


# ================================= رسم نمودارها ===================================
def plot_learning_curves(history, name):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history['train_loss'], label='Train'); ax[0].plot(history['val_loss'], label='Val')
    ax[0].set_title(f'{name} — Loss'); ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Loss'); ax[0].legend()
    ax[1].plot(history['train_acc'], label='Train'); ax[1].plot(history['val_acc'], label='Val')
    ax[1].set_title(f'{name} — Accuracy'); ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy'); ax[1].legend()
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'{name}_curves.png')
    plt.savefig(path, dpi=300); plt.close(fig)
    return path


def plot_confusion(labs, preds, name):
    cm = confusion_matrix(labs, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Healthy', 'Patient'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name} — Confusion Matrix')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'{name}_confusion.png')
    plt.savefig(path, dpi=300); plt.close(fig)
    return path


# ============================== اجرای یک مدل ======================================
def run_single_model(name, kind, channel_list, builder_fn, train_df, val_df, test_df):
    log_section(f'🚀 {name}')
    t0 = time.time()
    train_loader, val_loader, test_loader = make_loaders(kind, channel_list, train_df, val_df, test_df)

    model = builder_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    model, history = train_model(model, train_loader, val_loader, EPOCHS, LR_MAX, name)

    test_acc, test_auc, prec, rec, f1, preds, labs = evaluate_model(model, test_loader)
    train_minutes = (time.time() - t0) / 60.0

    print(f'  📌 Test -> Acc={test_acc:.4f} AUC={test_auc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} '
          f'| زمان: {train_minutes:.1f} دقیقه')
    print(confusion_matrix(labs, preds))
    print(classification_report(labs, preds, target_names=['Healthy', 'Patient'], zero_division=0))

    ckpt_path = os.path.join(CKPT_DIR, f'{name}.pth')
    torch.save(model.state_dict(), ckpt_path)
    meta = {
        'name': name, 'kind': kind, 'channels': channel_list, 'img_size': IMG_SIZE,
        'test_accuracy': round(test_acc, 4), 'test_precision': round(prec, 4),
        'test_recall': round(rec, 4), 'test_f1': round(f1, 4),
    }
    with open(os.path.join(CKPT_DIR, f'{name}_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    curve_path = plot_learning_curves(history, name)
    cm_path = plot_confusion(labs, preds, name)

    del model; torch.cuda.empty_cache()

    return {
        'Model': name, 'Params (M)': round(n_params, 3),
        'Test Accuracy': round(test_acc, 4), 'Test Precision': round(prec, 4),
        'Test Recall': round(rec, 4), 'Test F1': round(f1, 4),
        'Train time (min)': round(train_minutes, 1),
        'Checkpoint': ckpt_path, 'Curves plot': curve_path, 'Confusion plot': cm_path,
    }


# ==================================== main ======================================
MODEL_ZOO = [
    # ---- فاز ۱: مقایسه‌ی بک‌بون‌های استاندارد (ورودی RGB خام) ----
    # هر ResNet<depth> اینجا baseline گروه نوآوری‌های همون عمق در فاز ۲ است.
    {'name': 'VGG16_BN',          'kind': 'rgb', 'channels': None, 'builder': build_vgg16},
    {'name': 'ResNet18',          'kind': 'rgb', 'channels': None, 'builder': lambda: build_resnet(18)},
    {'name': 'ResNet34',          'kind': 'rgb', 'channels': None, 'builder': lambda: build_resnet(34)},
    {'name': 'ResNet50',          'kind': 'rgb', 'channels': None, 'builder': lambda: build_resnet(50)},
    {'name': 'ResNet101',         'kind': 'rgb', 'channels': None, 'builder': lambda: build_resnet(101)},
    {'name': 'EfficientNet_B0',   'kind': 'rgb', 'channels': None, 'builder': build_efficientnet_b0},
    {'name': 'MobileNetV3_Large', 'kind': 'rgb', 'channels': None, 'builder': build_mobilenet_v3},
]

# ---- فاز ۲: نوآوری‌ها - روی هر سه عمق ResNet18/50/101 تکرار شده. اگه
# لازم نیست همه‌شون اجرا بشن (مثلاً فاز ۱ رو قبلاً جدا اجرا کردید)،
# می‌تونید هر عمق رو از این لیست حذف کنید.
INNOVATION_DEPTHS = [18, 50, 101]
for _depth in INNOVATION_DEPTHS:
    MODEL_ZOO += [
        {'name': f'ResNet{_depth}_MorphChannels', 'kind': 'multichannel', 'channels': MORPH_CHANNELS,
         'builder': lambda d=_depth: MorphChannelsResNet(len(MORPH_CHANNELS), depth=d)},
        {'name': f'ResNet{_depth}_GradientChannels', 'kind': 'multichannel', 'channels': GRADIENT_CHANNELS,
         'builder': lambda d=_depth: MorphChannelsResNet(len(GRADIENT_CHANNELS), depth=d)},
        {'name': f'ResNet{_depth}_MorphChannelsFusion', 'kind': 'multichannel', 'channels': MORPH_CHANNELS,
         'builder': lambda d=_depth: ChannelFusionResNet(len(MORPH_CHANNELS), depth=d)},
        {'name': f'ResNet{_depth}_GradientChannelsFusion', 'kind': 'multichannel', 'channels': GRADIENT_CHANNELS,
         'builder': lambda d=_depth: ChannelFusionResNet(len(GRADIENT_CHANNELS), depth=d)},
        {'name': f'ResNet{_depth}_Attention', 'kind': 'rgb', 'channels': None,
         'builder': lambda d=_depth: AttentionResNet(depth=d)},
        {'name': f'ResNet{_depth}_MultiScaleAttention', 'kind': 'rgb', 'channels': None,
         'builder': lambda d=_depth: MultiScaleAttentionResNet(depth=d)},
        {'name': f'ResNet{_depth}_Inception', 'kind': 'rgb', 'channels': None,
         'builder': lambda d=_depth: InceptionResNet(depth=d)},
        {'name': f'ResNet{_depth}_Proposed_Combined', 'kind': 'multichannel', 'channels': MORPH_CHANNELS,
         'builder': lambda d=_depth: ProposedResNet(len(MORPH_CHANNELS), depth=d)},
    ]


def run_comparison():
    df = pd.read_csv(CSV_FILE)
    log_dataset_overview(df)

    train_pool_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df['label'], random_state=SEED)
    train_df, val_df = train_test_split(
        train_pool_df, test_size=VAL_SIZE, stratify=train_pool_df['label'], random_state=SEED)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    log_split_table(train_df, val_df, test_df)

    log_section('🧪 مدل‌هایی که آموزش داده خواهند شد')
    print_table(pd.DataFrame([{'Model': c['name'], 'Kind': c['kind'],
                                'Channels': ','.join(c['channels']) if c['channels'] else 'RGB'} for c in MODEL_ZOO]))

    results = [run_single_model(c['name'], c['kind'], c['channels'], c['builder'], train_df, val_df, test_df)
               for c in MODEL_ZOO]

    result_df = pd.DataFrame(results)
    result_df.to_csv(os.path.join(OUT_DIR, 'full_results_with_paths.csv'), index=False)

    metrics_df = result_df[['Model', 'Test Accuracy', 'Test Precision', 'Test Recall', 'Test F1']] \
        .sort_values('Test Accuracy', ascending=False).reset_index(drop=True)
    log_section('📊 جدول مقایسه‌ی نهایی (فقط معیارهای اصلی)')
    print_table(metrics_df)
    metrics_df.to_csv(os.path.join(OUT_DIR, 'final_metrics_comparison.csv'), index=False)

    fig, ax = plt.subplots(figsize=(max(9, len(metrics_df) * 1.3), 5))
    x = np.arange(len(metrics_df)); width = 0.2
    for i, col in enumerate(['Test Accuracy', 'Test Precision', 'Test Recall', 'Test F1']):
        ax.bar(x + i * width, metrics_df[col], width, label=col)
    ax.set_xticks(x + 1.5 * width); ax.set_xticklabels(metrics_df['Model'], rotation=30, ha='right')
    ax.set_ylim(0, 1); ax.legend()
    ax.set_title('مقایسه‌ی معیارهای اصلی بین همه‌ی مدل‌ها')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'final_metrics_comparison.png'), dpi=300)
    plt.show()

    return metrics_df


if __name__ == '__main__':
    metrics_df = run_comparison()
    best = metrics_df.iloc[0]
    print(f"\n🏆 بهترین مدل: {best['Model']}  (Test Accuracy={best['Test Accuracy']:.4f})")
