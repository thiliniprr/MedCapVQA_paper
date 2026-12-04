import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
import json
from PIL import Image
from transformers import Qwen2VLProcessor


class MedVQADataset(Dataset):
    """Dataset for full VLM training - Questions + Images only."""

    def __init__(self, data_config, model_config, mode='train'):
        self.data_config = data_config
        self.model_config = model_config
        self.mode = mode

        if mode == 'train':
            self.metadata = pd.read_csv(
                data_config['train_metadata_path'], sep='|'
            )
        else:
            self.metadata = pd.read_csv(
                data_config['val_metadata_path'], sep='|'
            )

        self.image_dir = data_config['image_dir']
        self.is_binary = 'binary' in data_config['train_metadata_path'].lower()

        if not self.is_binary:
            with open(data_config['output_classes_file'], 'r') as f:
                self.answers_dict = json.load(f)
            print(f"Loaded {len(self.answers_dict)} answer classes")

        # Load processor
        self.processor = Qwen2VLProcessor.from_pretrained(
            model_config['vlm_model_name'],
            min_pixels=model_config['min_pixels'],
            max_pixels=model_config['max_pixels'],
        )

        # Validate data
        self.valid_indices = []
        skipped = 0

        print(f"Validating data for {mode}...")
        for idx in range(len(self.metadata)):
            row = self.metadata.iloc[idx]

            img_path = self._find_image_path(row['Image_ID'])
            if img_path is None:
                skipped += 1
                continue

            label = self._process_label(row['Answer'])
            if label is None:
                skipped += 1
                continue

            self.valid_indices.append(idx)

        print(f"Valid: {len(self.valid_indices)}, Skipped: {skipped}")

    def _find_image_path(self, image_id):
        for ext in ['', '.jpg', '.jpeg', '.png', '.dcm', '.nii.gz']:
            path = os.path.join(self.image_dir, f"{image_id}{ext}")
            if os.path.exists(path):
                return path
        return None

    def _process_label(self, answer_text):
        if self.is_binary:
            if str(answer_text).lower().strip() in ['yes', '1', 'true']:
                return 0.0
            else:
                return 1.0
        else:
            answer_text = str(answer_text).strip()
            if answer_text in self.answers_dict:
                return self.answers_dict[answer_text]
            return None

    def _load_image(self, image_id):
        img_path = self._find_image_path(image_id)
        try:
            return Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  Error loading {img_path}: {e}")
            return None

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        row = self.metadata.iloc[real_idx]

        image_id = row['Image_ID']
        question = str(row['Question']).strip()
        answer_text = str(row['Answer']).strip()

        # Load image
        image = self._load_image(image_id)
        if image is None:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        # Simple prompt - question + image only
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": (
                        f"Answer the following medical question "
                        f"about this image: {question}"
                    )},
                ],
            }
        ]

        text_prompt = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text_prompt],
            images=[image],
            return_tensors="pt",
            padding=False,
        )

        processed = {k: v.squeeze(0) for k, v in inputs.items()}

        # Label
        label = self._process_label(answer_text)
        if self.is_binary:
            processed['labels'] = torch.tensor(label, dtype=torch.float32)
        else:
            processed['labels'] = torch.tensor(label, dtype=torch.long)

        return processed


class CachedFeatureDataset(Dataset):
    """Dataset for fast training on pre-extracted VLM features."""

    def __init__(self, data_config, model_config, mode='train'):
        feat_dir = os.path.join(
            model_config['feature_cache_dir'], mode
        )

        print(f"Loading cached features from {feat_dir}...")
        self.features = torch.load(
            os.path.join(feat_dir, 'features.pt'),
            map_location='cpu',
            weights_only=True
        )
        self.labels = torch.load(
            os.path.join(feat_dir, 'labels.pt'),
            map_location='cpu',
            weights_only=True
        )
        print(f"Loaded {len(self.labels)} samples, "
              f"feature dim: {self.features.shape[1]}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def collate_fn(batch):
    """Custom collate for VLM batches with variable-length sequences."""
    collated = {}
    keys = batch[0].keys()

    for key in keys:
        tensors = [item[key] for item in batch]

        if key == 'pixel_values':
            collated[key] = torch.cat(tensors, dim=0)

        elif key == 'image_grid_thw':
            collated[key] = torch.stack(tensors, dim=0)

        elif key == 'labels':
            collated[key] = torch.stack(tensors, dim=0)

        elif key in ['input_ids', 'attention_mask']:
            max_len = max(t.shape[0] for t in tensors)
            padded = torch.zeros(
                len(tensors), max_len, dtype=tensors[0].dtype
            )
            for j, t in enumerate(tensors):
                padded[j, :t.shape[0]] = t
            collated[key] = padded

        else:
            try:
                collated[key] = torch.stack(tensors, dim=0)
            except Exception:
                collated[key] = tensors

    return collated