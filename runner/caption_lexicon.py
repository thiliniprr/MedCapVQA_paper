"""
Keyword lexicon linking VQA-Med 2019 answers to the words a caption uses for them.

Used by
  caption_attribute_analysis.py   does the caption state the image's modality / plane / organ?
  runner_core.py (--test-perturb) remove these words from the test captions and re-score

Each question type has families (e.g. modality: ct, mri, xray, ...). A family has
  * a regular expression that finds it in caption text, and
  * rules that map a VQA-Med answer (and, for modality, its question) to the family.
Matching is keyword based. It is deliberately simple and transparent; the clinician audit
(make_audit_sheet.py) is the check on it. Edit the patterns here to tighten or widen it.
"""
import re

# --------------------------------------------------------------------------- caption patterns
FAMILIES = {
    'modality': {
        'ct': r'\bct\b|\bcta\b|computed tomograph|\bcat scan|tomogra(?:m|ph)',
        'mri': r'\bmri?\b|magnetic resonance|\bt1\b|\bt2\b|t1-?weighted|t2-?weighted|\bflair\b|diffusion|\bdwi\b|\badc\b|gadolinium|\bmra\b|\bstir\b',
        'xray': r'x-?ray|radiograph|plain film|\bxr\b|\bcxr\b|\bkub\b',
        'ultrasound': r'ultrasound|ultrasonograph|sonograph|\bus\b|doppler|echocardiogra|\becho\b',
        'angiography': r'angiogra|arteriogra|venogra|\bdsa\b',
        'mammography': r'mammogra',
        'nuclear': r'nuclear|scintigra|\bpet\b|\bspect\b|bone scan|radionuclide|\bnm\b',
        'fluoroscopy': r'fluorosc|barium|upper gi|\bugi\b|small bowel follow|\bsbft\b|esophagra|swallow study|enema|myelogra|cystogra|urogra|\bivp\b|hysterosalpingogra',
    },
    'plane': {
        'axial': r'\baxial\b|transverse|cross-?section',
        'sagittal': r'sagittal',
        'coronal': r'coronal',
        'frontal': r'\bap\b|\bpa\b|frontal(?! (?:lobe|lobes|sinus|sinuses|bone|horn|horns|region|cortex|gyrus|lobar|bossing))|antero-?posterior|postero-?anterior',
        'lateral': r'\blateral (?:view|projection|radiograph|film|image|x-?ray)|\blateral\b(?! (?:aspect|wall|side|margin|border|ventricle|segment|meniscus|malleolus|condyle|femoral|tibial))',
        'oblique': r'oblique',
        'longitudinal': r'longitudinal',
        '3d': r'\b3d\b|three-?dimensional|reconstruct|volume render|\bmip\b',
        'mammo': r'craniocaudal|\bcc\b|\bmlo\b|mediolateral',
        'decubitus': r'decubitus',
    },
    'organ': {
        'skull and contents': r'brain|cerebr|intracranial|skull|cranial|\bhead\b|cerebell|pituitar|sella|frontal lobe|temporal lobe|parietal|occipital|basal ganglia|thalam|meninge|dural|subdural|epidural',
        'face, sinuses, and neck': r'\bface\b|facial|sinus|\bneck\b|orbit|mandib|maxill|nasal|thyroid|parotid|laryn|pharyn|temporal bone|\bjaw\b|salivary|tonsil|submandibular',
        'spine and contents': r'spine|spinal|vertebr|lumbar|sacr|intervertebral|\bdisc\b|\bdisk\b|cord\b|cauda',
        'lung, mediastinum, pleura': r'\blung|pulmonar|\bchest\b|thora|mediastin|pleura|bronch|trache|alveol',
        'heart and great vessels': r'\bheart\b|cardiac|aort|coronary|pericard|myocard|atri(?:um|al)\b|cardio',
        'gastrointestinal': r'abdom|liver|hepat|bowel|colon|stomach|gastr|pancrea|spleen|gallbladder|biliar|esophag|oesophag|duoden|append|rect(?:um|al)\b|intestin|\bbile\b|jejun|ile(?:um|al)\b|cec(?:um|al)\b|peritone',
        'genitourinary': r'kidney|renal|bladder|uter|ovar|prostat|test(?:is|icular)|scrot|ureter|adrenal|cervix|vagin|urinar|\bpelvi(?:s|c)\b|endometri',
        'musculoskeletal': r'\bbone|knee|\bhip\b|shoulder|joint|femur|femoral|tibia|fibula|humer|ankle|wrist|elbow|\bhand\b|\bfoot\b|muscle|tendon|ligament|fractur|extremit|\blimb|menisc|cartilag|osseous|\bradius\b|\bulna\b|patell|calcane|clavic|scapul|pelvic bone',
        'breast': r'breast|mammar',
        'vascular and lymphatic': r'vascular|vessel|arter|\bvein|venous|lymph|aneurysm|thromb|embol|varic|fistula',
    },
}
COMPILED = {t: {f: re.compile(p, re.I) for f, p in fam.items()} for t, fam in FAMILIES.items()}
TYPES = ('modality', 'plane', 'organ')


# --------------------------------------------------------------------------- answers -> families
def modality_family(answer, question=''):
    """Family of a modality answer (None when the answer does not identify one, e.g. 'iv', 'no')."""
    a, q = answer.lower().strip(), question.lower()
    if a in ('yes', 'no'):
        if a == 'yes':
            if re.search(r'\bct\b', q):
                return 'ct'
            if re.search(r'\bmri?\b|t1|t2|flair', q):
                return 'mri'
        return None
    if a in ('contrast', 'noncontrast', 'noncontrast (mri)', 'iv', 'gi', 'gi and iv', 'gi and iv contrast'):
        if 'mri' in a or re.search(r'\bmri?\b', q):
            return 'mri'
        if re.search(r'\bct\b', q):
            return 'ct'
        return None
    rules = [('angiography', r'^an\b|angio(?!.*ct)|venogra|arteriogra'), ('ct', r'\bct\b|\bcta\b'), ('mri', r'^mr\b|\bmr -|^t1|^t2|flair|adc|dwi|gadolinium|mra|stir|\bmr\b'),
             ('xray', r'^xr\b|plain film|x-?ray'), ('ultrasound', r'^us\b|ultrasound|doppler'), ('mammography', r'mammo'),
             ('nuclear', r'^nm\b|nuclear|\bpet\b|spect'),
             ('fluoroscopy', r'^ugi\b|upper gi|sbft|small bowel|barium|^be\b|enema|myelogra|esophagram|^gi\b|fluoro')]
    for fam, pat in rules:
        if re.search(pat, a):
            return fam
    return None


PLANE_MAP = {'axial': 'axial', 'transverse': 'axial', 'sagittal': 'sagittal', 'coronal': 'coronal',
             'ap': 'frontal', 'pa': 'frontal', 'frontal': 'frontal', 'lateral': 'lateral', 'oblique': 'oblique',
             'longitudinal': 'longitudinal', '3d reconstruction': '3d', 'decubitus': 'decubitus'}


def plane_family(answer, question=''):
    a = answer.lower().strip()
    if a.startswith('mammo'):
        return 'mammo'
    return PLANE_MAP.get(a)


def organ_families(answer, question=''):
    """Organ answers can be multi-label ('a#b'); returns the set of families."""
    return {p.strip() for p in answer.lower().split('#') if p.strip() in FAMILIES['organ']}


def gold_families(qtype, answer, question=''):
    if qtype == 'modality':
        f = modality_family(answer, question)
        return {f} if f else set()
    if qtype == 'plane':
        f = plane_family(answer, question)
        return {f} if f else set()
    if qtype == 'organ':
        return organ_families(answer, question)
    return set()


# --------------------------------------------------------------------------- captions
def families_in(caption, qtype):
    text = caption or ''
    return {f for f, rx in COMPILED[qtype].items() if rx.search(text)}


def caption_status(caption, qtype, gold):
    """'correct' (a gold family is mentioned), 'wrong' (only other families are mentioned),
    'absent' (nothing of this type is mentioned), or 'n/a' (the answer has no family)."""
    if not gold:
        return 'n/a'
    found = families_in(caption, qtype)
    if found & gold:
        return 'correct'
    return 'wrong' if found else 'absent'


WHOLE_WORD = {t: {f: re.compile(r'[\w-]*(?:' + p + r')[\w-]*', re.I) for f, p in fam.items()}
              for t, fam in FAMILIES.items()}


def remove_type_words(caption, qtypes):
    """Caption with every word of the given question types' lexicons removed (perturbation test).
    Whole words are removed (e.g. 'fracture', 'T2-weighted'), not only the matched stem."""
    text = caption or ''
    for t in qtypes:
        for rx in WHOLE_WORD[t].values():
            text = rx.sub(' ', text)
    text = re.sub(r'\s+([,.;:])', r'\1', text)
    return ' '.join(text.split())
