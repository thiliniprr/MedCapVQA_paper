import os
import pandas as pd
from torch.utils.data.dataset import Dataset
from utils import load_answers_dict
import torch
from transformers import AutoTokenizer
import numpy as np


class CaptionVQADataGenerator(Dataset):
    def __init__(self, data_config, mode='train', dataframe=None,
                 answers_dict=None, n_classes=None):
        """
        Args:
            data_config: Configuration dictionary
            mode: 'train', 'val', or 'test'
            dataframe: Optional pre-built DataFrame
            answers_dict: Answers dictionary (required for multiclass)
            n_classes: 1 = binary, >1 = multiclass
        """
        super(CaptionVQADataGenerator, self).__init__()

        self.mode = mode
        self.data_config = data_config

        # ================================================
        # Binary vs multiclass from n_classes ONLY
        # ================================================
        self.n_classes = n_classes if n_classes is not None else 1
        self.is_binary = (self.n_classes == 1)

        # Error counter for monitoring fallback usage
        self.error_count = 0

        # Load data
        if dataframe is not None:
            self.caption_data = dataframe.copy().reset_index(drop=True)
            print(f"Using provided DataFrame: {len(self.caption_data)} samples for {mode}")
        else:
            if mode == 'train':
                self.caption_file = data_config['train_captions_path']
            elif mode == 'val':
                self.caption_file = data_config['val_captions_path']
            else:
                self.caption_file = data_config['test_captions_path']

            if not os.path.exists(self.caption_file):
                raise FileNotFoundError(f"Caption file not found: {self.caption_file}")

            self.caption_data = pd.read_csv(self.caption_file, encoding='utf-8')
            print(f"Loaded {len(self.caption_data)} samples for {mode}")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(data_config['bert_model'])

        # Answers dictionary
        if self.is_binary:
            self.answers_dict = {}
            self.inv_answers_dict = {}
        elif answers_dict is not None:
            self.answers_dict = answers_dict
            self.inv_answers_dict = {v: k for k, v in answers_dict.items()}
        else:
            self.answers_dict = load_answers_dict(data_config['output_classes_file'])
            self.inv_answers_dict = {v: k for k, v in self.answers_dict.items()}

        # Text processing parameters
        self.max_caption_length = data_config['max_caption_length']
        self.max_question_length = data_config['max_question_length']

        # Preprocess
        self._preprocess_data()

        # Verify labels for multiclass
        if not self.is_binary:
            self._verify_label_coverage()

        self.class_distribution = self.caption_data['Answer'].value_counts()

        print(f"  Mode           : {mode}")
        print(f"  Classification : {'Binary' if self.is_binary else f'Multiclass ({self.n_classes} classes)'}")
        print(f"  Unique answers : {self.caption_data['Answer'].nunique()}")
        print(f"  Samples        : {len(self.caption_data)}")

    def _preprocess_data(self):
        required_cols = ['Caption', 'Question', 'Answer']
        for col in required_cols:
            if col not in self.caption_data.columns:
                raise ValueError(f"Missing column '{col}'")

        self.caption_data['Caption'] = self.caption_data['Caption'].fillna('').astype(str)
        self.caption_data['Question'] = self.caption_data['Question'].fillna('').astype(str)
        self.caption_data['Answer'] = self.caption_data['Answer'].fillna('').astype(str)

        initial_len = len(self.caption_data)

        # Also filter empty answers
        self.caption_data = self.caption_data[
            (self.caption_data['Caption'].str.strip() != '') &
            (self.caption_data['Question'].str.strip() != '') &
            (self.caption_data['Answer'].str.strip() != '')
        ].reset_index(drop=True)

        removed = initial_len - len(self.caption_data)
        if removed > 0:
            print(f"  Removed {removed} empty samples (caption, question, or answer)")

    def _verify_label_coverage(self):
        data_answers = set(self.caption_data['Answer'].unique())
        dict_answers = set(self.answers_dict.keys())
        missing = data_answers - dict_answers

        if missing:
            print(f"  Warning: {len(missing)} answers NOT in dict -> removing those samples")
            for ans in sorted(missing):
                count = len(self.caption_data[self.caption_data['Answer'] == ans])
                print(f"    '{ans}' ({count} samples)")

            before = len(self.caption_data)
            self.caption_data = self.caption_data[
                self.caption_data['Answer'].isin(dict_answers)
            ].reset_index(drop=True)
            print(f"  Removed {before - len(self.caption_data)} samples")
        else:
            print(f"  All answers covered in dict")

    def __len__(self):
        return len(self.caption_data)

    def __getitem__(self, idx):
        try:
            row = self.caption_data.iloc[idx]
            caption = str(row['Caption']).strip()
            question = str(row['Question']).strip()
            answer = str(row['Answer']).strip()

            caption_enc = self.tokenize_text(caption, self.max_caption_length)
            question_enc = self.tokenize_text(question, self.max_question_length)
            label = self.process_label(answer)

            return caption_enc, question_enc, label
        except Exception as e:
            # Log errors with a counter
            self.error_count += 1
            if self.error_count <= 10:
                print(f"Warning: Error item {idx}: {e}")
            elif self.error_count == 11:
                print(f"Warning: Suppressing further error messages (total so far: {self.error_count})")
            return self.get_default_item()

    def tokenize_text(self, text, max_length):
        enc = self.tokenizer(
            text, add_special_tokens=True, max_length=max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0)
        }

    def process_label(self, answer_text):
        if self.is_binary:
            if answer_text.lower().strip() in ['yes', '1', 'true', 'positive']:
                return torch.tensor(1.0)
            else:
                return torch.tensor(0.0)
        else:
            if answer_text in self.answers_dict:
                return torch.tensor(self.answers_dict[answer_text], dtype=torch.long)
            else:
                print(f"  Warning: Unknown answer: '{answer_text}'")
                return torch.tensor(-1, dtype=torch.long)

    def get_default_item(self):
        """Return a safe default item matching the expected label type."""
        cap = self.tokenize_text("Medical image.", self.max_caption_length)
        que = self.tokenize_text("What is shown?", self.max_question_length)
        # Return the label dtype: float for binary, long for multiclass
        if self.is_binary:
            label = torch.tensor(0.0)
        else:
            label = torch.tensor(0, dtype=torch.long)
        return cap, que, label

    def get_sample_info(self, idx):
        row = self.caption_data.iloc[idx]
        return {
            'image_id': row.get('Image_ID', f'sample_{idx}'),
            'caption': row['Caption'],
            'question': row['Question'],
            'answer': row['Answer']
        }

    def get_answer_text(self, label_idx):
        if self.is_binary:
            return "yes" if label_idx == 1 else "no"
        return self.inv_answers_dict.get(int(label_idx), f"unknown_{label_idx}")