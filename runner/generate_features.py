#!/usr/bin/env python3
"""
Precomputed inputs of Models A-E, written to the shared feature folders in the dataset folder
(runner_core.FEATURE_DIRS), where the models read them. Existing files are kept unless --overwrite.

  model  image step  image features                                           question features (per data configuration)
  A      vgg19       <dataset>/features/all/<Image_ID>.npz            512-d   (FastText vectors are read by A itself)
  B      vgg19       <dataset>/features/all/<Image_ID>.npz            512-d   <dataset>/precomputedtext_<task>_official/<split>/<row>.npy
  C, D   med3d       <dataset>/3DmedFeatures518/<Image_ID>.npy.npz    512-d   (the same question features)
  E      vit         <dataset>/MedViT_Image_Features/<Image_ID>.pt    (3, 224, 224) pixel tensor (the same)

  vgg19  VGG-19 (ImageNet), conv5 average-pooled
  med3d  MedicalNet 3D ResNet-18 (Med3D), layer4 average-pooled (weights: <dataset>/pretrained/resnet_18_23dataset.pth)
  vit    pixel tensors for the ViT inside Model E (float16)
  text   BioBERT (dmis-lab/biobert-base-cased-v1.2) last hidden state, 256 tokens, float16, one file per row of
         the split file, plus <split dir>/test_as_val/val -> ../test (the runner loads the test set as 'val')

Image features cover every image in --image-dir; question features cover the three official split files of
--task. Model G's (frozen Qwen2-VL) features are built by the runner (--model G --prepare-only) into
<dataset>/vlm_features_<task>_official/. Model F (MedCapVQA) reads captions and needs no features.

Usage
  python generate_features.py prefetch                         # login node: download the weights
  python generate_features.py --model B --task multiclass      # B's image features + multiclass question features
  python generate_features.py --model A                        # image features only (A has no BioBERT features)
"""
import argparse
import os
import shutil
import sys
import time
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_core as rc  # noqa: E402

DATASET = rc.DATASET
ROOT = rc.DEFAULT_ROOT
MED3D_WEIGHTS = DATASET + '/pretrained/resnet_18_23dataset.pth'
MODEL_STEPS = {'A': ('vgg19',), 'B': ('vgg19', 'text'), 'C': ('med3d', 'text'), 'D': ('med3d', 'text'),
               'E': ('vit', 'text')}
DEFAULTS = {
    'image_dir': DATASET + '/Images',
    'vit_model': 'google/vit-base-patch16-224',           # vit_model_name in E model_config
    'bert_model': 'dmis-lab/biobert-base-cased-v1.2',     # bert_model in E config
    'max_length': 256,                                    # max_text_length in E config
}
IMAGE_EXTS = ['', '.jpg', '.jpeg', '.png']                # as in Aquanet_Bio_VLM/data_generator.py
STEPS = ['vgg19', 'med3d', 'vit', 'text']


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def read_csv(path):
    return pd.read_csv(path, sep='|', encoding='latin1', dtype=str, keep_default_na=False)


def image_ids(args):
    if not args.split_images:
        names = sorted(os.listdir(args.image_dir))
        return sorted({os.path.splitext(n)[0] for n in names if not n.startswith('.')})
    ids = set()
    for path in rc.split_paths(args.task, args.splits_dir).values():
        ids.update(read_csv(path)['Image_ID'].astype(str).str.strip())
    return sorted(ids)


def find_image(image_dir, image_id):
    for ext in IMAGE_EXTS:
        p = os.path.join(image_dir, image_id + ext)
        if os.path.isfile(p):
            return p
    return None


def todo(ids, out_dir, suffix, overwrite):
    os.makedirs(out_dir, exist_ok=True)
    if overwrite:
        return list(ids)
    return [i for i in ids if not os.path.exists(os.path.join(out_dir, i + suffix))]


def batched(items, n):
    for k in range(0, len(items), n):
        yield items[k:k + n]


def device():
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def report(name, n_done, n_missing, t0):
    print('{}: wrote {} files in {:.1f} min{}'.format(
        name, n_done, (time.time() - t0) / 60,
        ', {} images not found'.format(n_missing) if n_missing else ''))


# ---------------------------------------------------------------------------
# vgg19 (A, B)
# ---------------------------------------------------------------------------
def step_vgg19(args):
    import torch
    from PIL import Image
    from torchvision import models, transforms
    ids = todo(image_ids(args), args.vgg_dir, '.npz', args.overwrite)
    print('vgg19: {} images to process -> {}'.format(len(ids), args.vgg_dir))
    if not ids:
        return
    weights = None if args.random_weights else models.VGG19_Weights.IMAGENET1K_V1
    net = models.vgg19(weights=weights).features.eval().to(device())
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    t0, done, missing = time.time(), 0, 0
    with torch.no_grad():
        for chunk in batched(ids, args.batch_size):
            imgs, keep = [], []
            for i in chunk:
                p = find_image(args.image_dir, i)
                if p is None:
                    missing += 1
                    continue
                imgs.append(tf(Image.open(p).convert('RGB')))
                keep.append(i)
            if not imgs:
                continue
            fmap = net(torch.stack(imgs).to(device()))              # (B, 512, 7, 7)
            vecs = fmap.mean(dim=(2, 3)).cpu().numpy().astype(np.float32)  # (B, 512)
            for i, v in zip(keep, vecs):
                np.savez(os.path.join(args.vgg_dir, i + '.npz'), v)
                done += 1
    report('vgg19', done, missing, t0)


# ---------------------------------------------------------------------------
# med3d (C, D): MedicalNet 3D ResNet-18 (Chen et al. 2019), shortcut type A
# ---------------------------------------------------------------------------
def build_med3d_resnet18(shortcut_type='A'):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv3x3x3(cin, cout, stride=1, dilation=1):
        return nn.Conv3d(cin, cout, kernel_size=3, stride=stride, padding=dilation,
                         dilation=dilation, bias=False)

    def downsample_basic_block(x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        pad = torch.zeros(out.size(0), planes - out.size(1), *out.shape[2:],
                          dtype=out.dtype, device=out.device)
        return torch.cat([out, pad], dim=1)

    class BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
            super().__init__()
            self.conv1 = conv3x3x3(inplanes, planes, stride, dilation)
            self.bn1 = nn.BatchNorm3d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = conv3x3x3(planes, planes, dilation=dilation)
            self.bn2 = nn.BatchNorm3d(planes)
            self.downsample = downsample

        def forward(self, x):
            res = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                res = self.downsample(x)
            return self.relu(out + res)

    class ResNet3D(nn.Module):
        def __init__(self, layers=(2, 2, 2, 2)):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm3d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, layers[0])
            self.layer2 = self._make_layer(128, layers[1], stride=2)
            self.layer3 = self._make_layer(256, layers[2], dilation=2)
            self.layer4 = self._make_layer(512, layers[3], dilation=4)

        def _make_layer(self, planes, blocks, stride=1, dilation=1):
            downsample = None
            if stride != 1 or self.inplanes != planes:
                if shortcut_type == 'A':
                    downsample = partial(downsample_basic_block, planes=planes, stride=stride)
                else:
                    downsample = nn.Sequential(
                        nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                        nn.BatchNorm3d(planes))
            layers = [BasicBlock(self.inplanes, planes, stride, dilation, downsample)]
            self.inplanes = planes
            layers += [BasicBlock(planes, planes, dilation=dilation) for _ in range(1, blocks)]
            return nn.Sequential(*layers)

        def forward(self, x):                                   # x: (B, 1, D, H, W)
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return x.mean(dim=(2, 3, 4))                        # (B, 512) penultimate features

    return ResNet3D()


def load_med3d(path, random_weights=False):
    import torch
    net = build_med3d_resnet18('A')
    if random_weights:
        return net
    if not os.path.isfile(path):
        sys.exit('med3d: weights not found at {}. Run "python generate_features.py prefetch" or '
                 'download resnet_18_23dataset.pth from huggingface.co/TencentMedicalNet/MedicalNet-Resnet18'
                 .format(path))
    ckpt = torch.load(path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    result = net.load_state_dict(sd, strict=False)
    if result.missing_keys:  # every backbone weight must come from the checkpoint
        sys.exit('med3d: checkpoint does not match the 3D ResNet-18; missing {} keys, e.g. {}'
                 .format(len(result.missing_keys), result.missing_keys[:5]))
    print('med3d: loaded {} tensors from {} (ignored {} head tensors)'.format(
        len(sd) - len(result.unexpected_keys), os.path.basename(path), len(result.unexpected_keys)))
    return net


def step_med3d(args):
    import torch
    from PIL import Image
    ids = todo(image_ids(args), args.med3d_dir, '.npy.npz', args.overwrite)
    print('med3d: {} images to process -> {}'.format(len(ids), args.med3d_dir))
    if not ids:
        return
    net = load_med3d(args.med3d_weights, args.random_weights).eval().to(device())
    size = args.med3d_size
    t0, done, missing = time.time(), 0, 0
    with torch.no_grad():
        for chunk in batched(ids, args.batch_size):
            vols, keep = [], []
            for i in chunk:
                p = find_image(args.image_dir, i)
                if p is None:
                    missing += 1
                    continue
                img = np.asarray(Image.open(p).convert('L').resize((size, size), Image.BILINEAR),
                                 dtype=np.float32)
                fg = img[img > 0]                       # MedicalNet: normalise with non-zero voxels
                mean, std = (fg.mean(), fg.std()) if fg.size else (img.mean(), img.std())
                vol = (img - mean) / (std if std > 0 else 1.0)
                vol[img == 0] = 0.0                     # background set to 0 (deterministic)
                vols.append(torch.from_numpy(vol)[None, None])   # (1, D=1, H, W)
                keep.append(i)
            if not vols:
                continue
            vecs = net(torch.stack(vols).to(device())).cpu().numpy().astype(np.float32)
            for i, v in zip(keep, vecs):
                np.savez(os.path.join(args.med3d_dir, i + '.npy.npz'), v)
                done += 1
    report('med3d', done, missing, t0)


# ---------------------------------------------------------------------------
# vit (E): pixel tensors for the ViT inside Model E (use_raw_images=True)
# ---------------------------------------------------------------------------
def step_vit(args):
    import torch
    from PIL import Image
    from transformers import ViTImageProcessor
    ids = todo(image_ids(args), args.vit_dir, '.pt', args.overwrite)
    print('vit: {} images to process -> {}'.format(len(ids), args.vit_dir))
    if not ids:
        return
    proc = ViTImageProcessor.from_pretrained(args.vit_model)
    t0, done, missing = time.time(), 0, 0
    for chunk in batched(ids, args.batch_size):
        imgs, keep = [], []
        for i in chunk:
            p = find_image(args.image_dir, i)
            if p is None:
                missing += 1
                continue
            imgs.append(Image.open(p).convert('RGB'))
            keep.append(i)
        if not imgs:
            continue
        pix = proc(images=imgs, return_tensors='pt')['pixel_values']   # (B, 3, 224, 224)
        pix = pix if args.fp32 else pix.half()
        for i, t in zip(keep, pix):
            torch.save(t.clone(), os.path.join(args.vit_dir, i + '.pt'))
            done += 1
    report('vit', done, missing, t0)


# ---------------------------------------------------------------------------
# text (B-E): BioBERT token features per question, indexed by CSV row
# ---------------------------------------------------------------------------
def step_text(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bert_model)
    bert = AutoModel.from_pretrained(args.bert_model).eval().to(device())
    t0 = time.time()
    text_dir = args.text_dir
    for mode, path in rc.split_paths(args.task, args.splits_dir).items():
        out_dir = os.path.join(text_dir, mode)
        os.makedirs(out_dir, exist_ok=True)
        qs = read_csv(path)['Question'].fillna('').astype(str).str.strip().tolist()
        rows = [k for k in range(len(qs))
                if args.overwrite or not os.path.exists(os.path.join(out_dir, '{}.npy'.format(k)))]
        print('text {}: {} of {} questions to encode -> {}'.format(mode, len(rows), len(qs), out_dir))
        with torch.no_grad():
            for chunk in batched(rows, args.batch_size):
                enc = tok([qs[k] for k in chunk], padding='max_length', truncation=True,
                          max_length=args.max_length, return_tensors='pt').to(device())
                hid = bert(**enc).last_hidden_state.cpu().numpy()    # (B, L, 768)
                hid = hid.astype(np.float32 if args.fp32 else np.float16)
                for k, h in zip(chunk, hid):
                    np.save(os.path.join(out_dir, '{}.npy'.format(k)), h)
    link = rc.ensure_test_as_val(text_dir)
    print('text: test set also reachable as {}/val'.format(link))
    print('text: done in {:.1f} min'.format((time.time() - t0) / 60))


# ---------------------------------------------------------------------------
# prefetch: download weights while internet is available (login node)
# ---------------------------------------------------------------------------
def step_prefetch(args):
    from torchvision import models
    models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
    print('prefetch: VGG-19 ImageNet weights cached')
    from transformers import AutoModel, AutoTokenizer, ViTImageProcessor, ViTModel
    AutoTokenizer.from_pretrained(args.bert_model)
    AutoModel.from_pretrained(args.bert_model)
    print('prefetch: {} cached'.format(args.bert_model))
    ViTImageProcessor.from_pretrained(args.vit_model)
    ViTModel.from_pretrained(args.vit_model)
    print('prefetch: {} cached'.format(args.vit_model))
    w = MED3D_WEIGHTS
    if not os.path.isfile(w):
        from huggingface_hub import hf_hub_download
        src = hf_hub_download('TencentMedicalNet/MedicalNet-Resnet18', 'resnet_18_23dataset.pth')
        os.makedirs(os.path.dirname(w), exist_ok=True)
        shutil.copy(src, w)
    print('prefetch: Med3D weights at {}'.format(w))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('steps', nargs='*', choices=STEPS + ['prefetch'],
                   help='default: the steps of --model (image features, and question features with --task)')
    p.add_argument('--model', choices=sorted(MODEL_STEPS), default=None)
    p.add_argument('--root', default=ROOT, help='MedCapVQA_V2 folder')
    for key, val in DEFAULTS.items():
        p.add_argument('--' + key.replace('_', '-'), default=val, type=type(val))
    p.add_argument('--med3d-size', type=int, default=224, help='image side length fed to Med3D')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--task', choices=sorted(rc.TASKS), default=None,
                   help='data configuration whose question features are written (text step)')
    p.add_argument('--splits-dir', default=None, help='prepared split files (default: the task default)')
    p.add_argument('--split-images', action='store_true',
                   help='only the images of the task\'s split files (default: every image in --image-dir)')
    p.add_argument('--overwrite', action='store_true', help='rewrite files that already exist')
    p.add_argument('--fp32', action='store_true', help='store ViT and text features as float32')
    p.add_argument('--random-weights', action='store_true', help=argparse.SUPPRESS)  # offline self-test only
    args = p.parse_args()

    if 'prefetch' in args.steps:
        step_prefetch(args)
        return
    if not args.model:
        p.error('--model is required')
    steps = args.steps or [s for s in MODEL_STEPS[args.model] if s != 'text' or args.task]
    if 'text' in steps and not args.task:
        p.error('the text step needs --task')
    args.vgg_dir = rc.FEATURE_DIRS['vgg19']
    args.med3d_dir = rc.FEATURE_DIRS['med3d']
    args.vit_dir = rc.FEATURE_DIRS['vit_pixels']
    args.med3d_weights = MED3D_WEIGHTS
    if args.task:
        args.text_dir = rc.FEATURE_DIRS['text'].format(task=args.task)
    for s in steps:
        if s not in MODEL_STEPS[args.model]:
            p.error('Model {} does not use the {} step'.format(args.model, s))
        print('=' * 20, 'Model', args.model, s, '=' * 20)
        globals()['step_' + s](args)


if __name__ == '__main__':
    main()
