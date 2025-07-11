import os
import json
import pandas as pd
import torch
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class AbbrDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Construct input text
        input_text = f"{row['context']} In this sentence, {row['sf']} means:"
        
        return {
            'input_text': input_text,
            'sf': row['sf'],
            'target_lf': row['target_lf'],
        }

class SelfCreatedQuestionsDataset(Dataset):
    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)
        expected_columns = ['word1', 'word2', 'question', 'answer']
        if not all(column in self.data.columns for column in expected_columns):
            raise ValueError(f"CSV file must contain the following columns: {expected_columns}, but see :{self.data.columns}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data.iloc[idx]
        
        return {
            'question': row['question'],
            'answer': row['answer'],
            'word1': row['word1'],
            'word2': row['word2'],
        }

def abbr_collate_fn(batch):
    """
    Collate function to batch the input text and target labels for the dataloader.
    """

    sfs = [item['sf'] for item in batch]
    input_texts = [item['input_text'] for item in batch]
    target_lfs = [item['target_lf'] for item in batch]

    # Return the input IDs, attention mask, and target token IDs
    return {
        'sfs': sfs,
        'input_texts': input_texts,
        'target_lfs': target_lfs,
    }

def self_created_questions_collate_fn(batch):
    questions = [item['question'] for item in batch]
    answers = [item['answer'] for item in batch]
    word1s = [item['word1'] for item in batch]
    word2s = [item['word2'] for item in batch]

    return {
        'questions': questions,
        'answers': answers,
        'word1s': word1s,
        'word2s': word2s,
    }

def create_dataloaders(dataset_csv, args, batch_size=32, train_split=0.0): # if train, train_split=0.8
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if 'casi' in dataset_csv.lower():
        full_dataset = AbbrDataset(dataset_csv)
    elif 'questions' in dataset_csv.lower():
        full_dataset = SelfCreatedQuestionsDataset(dataset_csv)
    else:
        raise NotImplementedError(f"Dataset {dataset_csv} not implemented")
    
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    ) # only use all for val

    if 'casi' in dataset_csv.lower():
        collate_fn = abbr_collate_fn
    elif 'questions' in dataset_csv.lower():
        collate_fn = self_created_questions_collate_fn
    else:
        raise NotImplementedError(f"Dataset {dataset_csv} not implemented")
    
    # Create dataloaders
    if train_split == 0.0:
        train_dataloader = None
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0
        )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    print(f"val_size: {val_size}")
    print(f"dataset_csv: {dataset_csv}")
    
    return train_dataloader, val_dataloader

def create_dataloaders_by_sf(dataset_csv_dir, batch_size=32, train_split=0.0):
    files = os.listdir(dataset_csv_dir)
    train_dataloaders = []
    val_dataloaders = []
    for file in files:
        file_path = os.path.join(dataset_csv_dir, file)
        train_dataloader, val_dataloader = create_dataloaders(file_path, batch_size=batch_size, train_split=train_split)
        val_dataloaders.append(val_dataloader)
    return val_dataloaders