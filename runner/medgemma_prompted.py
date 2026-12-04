"""
Prompted captions from the *base* MedGemma (google/medgemma-4b-it, no fine-tuning).

The fine-tuned MedCapVQA captioner takes no text prompt (it sees only 8 virtual image tokens), so
it cannot be conditioned on a question. Reviewer item 8 (question-conditioned vs generic captions)
therefore compares two prompts on the same base model:
  generic              "Describe this medical image in detail."   (the prompt used to build the
                       captioner's image embeddings)
  question-conditioned the question is put into the prompt
Used by generate_question_captions.py and caption_quality_rocov2.py (--with-base).
"""
import os
import sys
import time

GENERIC_PROMPT = 'Describe this medical image in detail.'
# A caption in the style of a journal figure legend (ROCOv2 references), for the zero-shot reference
# in caption_quality_rocov2.py: the generic prompt makes the instruction-tuned model answer with a
# chat-style report ("Here's a detailed description ... **Overall Impression:** ..."), which the
# n-gram metrics penalise for its wording rather than for its content.
CAPTION_PROMPT = ('Write the figure caption for this medical image, as it would appear in a journal article: '
                  'the imaging modality, the plane or view, the body region and the main finding, in one or '
                  'two sentences. Reply with the caption only: no introduction, headings, lists or markdown.')
QUESTION_PROMPT = ('Describe this medical image in detail, focusing on the findings needed to answer the '
                   'question: {question} Write a description of the image in full sentences; do not reply '
                   'with only the answer.')


def load(model_name='google/medgemma-4b-it', four_bit=True):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 \
        else torch.float32
    kw = {'device_map': 'auto', 'torch_dtype': dtype}
    if four_bit and torch.cuda.is_available():
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=dtype,
                                                       bnb_4bit_use_double_quant=True)
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = 'left'      # batched generation
    model = AutoModelForImageTextToText.from_pretrained(model_name, **kw)
    model.eval()
    print('loaded {} ({}, {})'.format(model_name, '4-bit' if 'quantization_config' in kw else 'full', dtype))
    return processor, model, dtype


def generate(processor, model, dtype, images, prompts, max_new_tokens=80, num_beams=1,
             repetition_penalty=1.2, no_repeat_ngram_size=3):
    """Captions for a batch: images (PIL) and prompts are lists of the same length."""
    import torch
    texts = [processor.apply_chat_template(
        [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': p}]}],
        tokenize=False, add_generation_prompt=True) for p in prompts]
    inputs = processor(text=texts, images=[[im] for im in images], return_tensors='pt', padding=True)
    inputs = inputs.to(model.device)
    if 'pixel_values' in inputs:
        inputs['pixel_values'] = inputs['pixel_values'].to(dtype)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=num_beams,
                             repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size)
    new = out[:, inputs['input_ids'].shape[1]:]
    return [' '.join(t.split()) for t in processor.batch_decode(new, skip_special_tokens=True)]


def run_items(items, out_csv, key_cols, args, open_image):
    """items: list of dicts with the key columns, 'image' (an id open_image() understands) and 'prompt'.
    Writes key columns + Caption to out_csv, resuming from the rows already there."""
    import csv
    done = set()
    if os.path.exists(out_csv) and not getattr(args, 'overwrite', False):
        with open(out_csv, encoding='utf-8') as f:
            done = {tuple(r[k] for k in key_cols) for r in csv.DictReader(f)}
    todo = [it for it in items if tuple(it[k] for k in key_cols) not in done]
    print('{}: {} done, {} to generate'.format(os.path.basename(out_csv), len(done), len(todo)))
    if not todo:
        return
    processor, model, dtype = load(args.base_model, not args.no_4bit)
    new = not os.path.exists(out_csv) or getattr(args, 'overwrite', False)
    t0 = time.time()
    with open(out_csv, 'w' if new else 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(list(key_cols) + ['Caption'])
        for k in range(0, len(todo), args.batch):
            chunk = todo[k:k + args.batch]
            imgs = [open_image(it['image']) for it in chunk]
            try:
                caps = generate(processor, model, dtype, imgs, [it['prompt'] for it in chunk],
                                args.max_new_tokens, args.num_beams, **getattr(args, 'gen_kwargs', {}))
            except Exception as e:      # e.g. out of memory on a large batch: retry one by one
                print('  batch failed ({}), retrying one at a time'.format(str(e)[:120]))
                caps = [generate(processor, model, dtype, [im], [it['prompt']], args.max_new_tokens,
                                 args.num_beams, **getattr(args, 'gen_kwargs', {}))[0] for im, it in zip(imgs, chunk)]
            for it, c in zip(chunk, caps):
                w.writerow([it[kc] for kc in key_cols] + [c])
            f.flush()
            if (k // args.batch) % 25 == 0:
                print('  {} / {} ({:.1f} min)  e.g. {}'.format(k + len(chunk), len(todo), (time.time() - t0) / 60,
                                                              caps[0][:120]))
                sys.stdout.flush()
    print('wrote {} captions in {:.1f} min -> {}'.format(len(todo), (time.time() - t0) / 60, out_csv))


def add_args(p):
    p.add_argument('--base-model', default='google/medgemma-4b-it')
    p.add_argument('--no-4bit', action='store_true', help='load in bf16 instead of 4-bit')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=80, help='as the fine-tuned captioner')
    p.add_argument('--num-beams', type=int, default=1, help='1 = greedy (fast); the captioner uses 3')
    p.add_argument('--overwrite', action='store_true')
