#!/usr/bin/env python3
"""
Structured captions for all VQA-Med images: modality, plane, organ system and abnormality.

The fine-tuned MedCapVQA captioner takes no text prompt, so the structured captions are written by
the base MedGemma-4B-it (google/medgemma-4b-it), prompted with a fixed template. The prompt contains
no question and no answer: one caption per image, the same for every question about that image.
The vocabulary hints (lists of planes and organ systems) only describe the format.

Output: <out> (default $MEDCAP_DATASET/medgemma_captions_structured.csv): Image_ID, Caption
        <out>_combined.csv  the structured fields followed by the current fine-tuned caption
        <out>_combined_noplane.csv  the same without the Plane field
        <out>.raw_v2.csv    the model output before clean-up
Resumes when resubmitted (images already captioned are skipped).

Usage
  python generate_structured_captions.py                      # all images in the current captions file
  python generate_structured_captions.py --limit 16 --out smoke.csv
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATASET = os.environ.get('MEDCAP_DATASET', str(HERE.parent / 'dataset'))
sys.path.insert(0, str(HERE))
import medgemma_prompted as mp  # noqa: E402

PROMPT = (
    'You are a radiologist. Describe this medical image using exactly this format, one line:\n'
    'Modality: <imaging modality, with the MRI sequence (e.g. T1, T2, FLAIR, DWI) or the CT/X-ray contrast '
    '(e.g. with IV contrast, non-contrast, GI contrast) when visible>. '
    'Plane: <image plane or projection, e.g. axial, sagittal, coronal, AP, PA, lateral, oblique, '
    'longitudinal, transverse, 3D reconstruction, mammography CC or MLO>. '
    'Organ system: <one of: skull and contents; face, sinuses, and neck; spine and contents; '
    'lung, mediastinum, pleura; heart and great vessels; gastrointestinal; genitourinary; '
    'musculoskeletal; breast; vascular and lymphatic>. '
    'Abnormality: <the main abnormal finding, or "normal" if the image looks normal>. '
    'Findings: <one short sentence>.')
FIELDS = ['Modality', 'Plane', 'Organ system', 'Abnormality', 'Findings']


FIELD_FIX = [(r'\bmod\w*\s*:', 'Modality:'), (r'\bplane\s*:', 'Plane:'), (r'\borgan\s*sys\w*\s*:', 'Organ system:'),
             (r'\babn\w*\s*:', 'Abnormality:'), (r'\bfind\w*\s*:', 'Findings:')]


def clean(text):
    """One line; field names normalised (the model sometimes misspells them)."""
    t = ' '.join(str(text).replace('*', ' ').split())
    t = re.sub(r'^(?:here is|sure)[^:]*:\s*', '', t, flags=re.I)
    for pat, rep in FIELD_FIX:
        t = re.sub(pat, rep, t, flags=re.I)
    return t.strip()


def field_coverage(df):
    return {f: float(round(100 * df['Caption'].str.contains(f + ':', case=False, regex=False).mean(), 1)) for f in FIELDS}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images-from', default=os.environ.get('MEDCAP_CAPTIONS', DATASET + '/medgemma_captions_new.csv'),
                   help='captions file whose Image_IDs are captioned (all 4,200 VQA-Med images)')
    p.add_argument('--image-dir', default=DATASET + '/Images')
    p.add_argument('--out', default=DATASET + '/medgemma_captions_structured.csv')
    p.add_argument('--limit', type=int, default=None)
    mp.add_args(p)
    p.set_defaults(max_new_tokens=140, batch=8)
    a = p.parse_args()
    # No repetition penalty: in transformers it also penalises every token of the PROMPT, which garbled
    # the field names ('Modally:', 'Abnormity:') and discouraged the listed terms (contrast, coronal, ...).
    a.gen_kwargs = {'repetition_penalty': 1.0, 'no_repeat_ngram_size': 0}
    ids = sorted(pd.read_csv(a.images_from, dtype=str, keep_default_na=False)['Image_ID'].str.strip().unique())
    if a.limit:
        ids = ids[:a.limit]
    from PIL import Image

    def open_image(i):
        for e in ('', '.jpg', '.jpeg', '.png'):
            f = os.path.join(a.image_dir, i + e)
            if os.path.isfile(f):
                return Image.open(f).convert('RGB')
        raise FileNotFoundError(i)

    raw = (a.out[:-4] if a.out.endswith('.csv') else a.out) + '.raw_v2.csv'   # v2: no repetition penalty
    mp.run_items([{'Image_ID': i, 'image': i, 'prompt': PROMPT} for i in ids], raw, ['Image_ID'], a, open_image)
    df = pd.read_csv(raw, dtype=str, keep_default_na=False).drop_duplicates('Image_ID', keep='last')
    df['Caption'] = df['Caption'].map(clean)
    df.loc[df['Caption'] == '', 'Caption'] = 'Medical image showing anatomical structures.'
    df[['Image_ID', 'Caption']].to_csv(a.out, index=False)
    print('{} structured captions -> {}'.format(len(df), a.out))
    # combined: the structured fields first, then the fine-tuned MedCapVQA caption
    cur = pd.read_csv(a.images_from, dtype=str, keep_default_na=False)
    cur['Image_ID'] = cur['Image_ID'].str.strip()
    cur = cur.drop_duplicates('Image_ID').set_index('Image_ID')['Caption']
    comb = df[['Image_ID']].copy()
    comb['Caption'] = [s.rstrip('. ') + '. Description: ' + cur.get(i, '').strip() for i, s in zip(df['Image_ID'], df['Caption'])]
    comb_out = (a.out[:-4] if a.out.endswith('.csv') else a.out) + '_combined.csv'
    comb.to_csv(comb_out, index=False)
    print('{} combined captions (structured fields + current caption) -> {}'.format(len(comb), comb_out))
    # the same without the Plane field: the base MedGemma mostly answers "axial", which contradicts the
    # current caption for coronal / sagittal images
    noplane = comb.copy()
    noplane['Caption'] = noplane['Caption'].map(lambda t: re.sub(r'Plane:[^.]*\.\s*', '', t, count=1))
    np_out = comb_out[:-4] + '_noplane.csv'
    noplane.to_csv(np_out, index=False)
    print('{} combined captions without the Plane field -> {}'.format(len(noplane), np_out))
    print('field present (% of captions):', field_coverage(df))
    for c in df['Caption'].head(3):
        print('  e.g.', c[:300])


if __name__ == '__main__':
    main()
