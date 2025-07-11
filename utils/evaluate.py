import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from data.dataloader import create_dataloaders
import torch.nn.functional as F
import pdb 
import copy

def generate_evaluate_results(model, dataloader, args, save_path=None):
    '''
        Generate evaluation results for the model on the CASI Dataset
    '''
    
    assert save_path is not None, "Please provide a save path for the results"

    csv_path = save_path
    json_path = save_path.replace('.csv', '.json')
    error_path = save_path.replace('.csv', 'errors.txt')
    
    if os.path.exists(csv_path):
        print(f"File {csv_path} already exists. Loading previous results.")
        df = pd.read_csv(csv_path)
    else:
        records = []
        model.eval()
        with torch.no_grad():
            for data in tqdm(dataloader, desc="Evaluating", total=len(dataloader)):
                sfs = data['sfs']
                inputs = data['input_texts']
                labels = data['target_lfs']
                actual_inputs = None
                
                if args.input_type == 'direct_answer':
                    actual_inputs = inputs
                else:
                    raise NotImplementedError(f"Input type {args.input_type} not implemented")
                assert actual_inputs is not None, "Actual input is None"
                output_dict = model(actual_inputs, max_new_tokens=30)

                output_texts = output_dict['generated_texts']
                
                for sf, actual_input, output_text, label in zip(sfs, actual_inputs, output_texts, labels):
                    records.append({
                        'sf': sf,
                        'input_text': actual_input,
                        'generated_output': output_text,
                        'ground_truth': label,
                    })

        df = pd.DataFrame(records)
    
    return df

def generate_evaluate_results_self_created_questions(model, dataloader, args, save_path=None):
    assert save_path is not None, "Please provide a save path for the results"

    csv_path = save_path
    json_path = save_path.replace('.csv', '.json')
    error_path = save_path.replace('.csv', 'errors.txt')
    
    if os.path.exists(csv_path):
        print(f"File {csv_path} already exists. Loading previous results.")
        df = pd.read_csv(csv_path)
    else:
        records = []
        model.eval()
        with torch.no_grad():
            for data in tqdm(dataloader, desc="Evaluating", total=len(dataloader)):
                questions = data["questions"]
                answers = data["answers"]
                word1s = data["word1s"]
                word2s = data["word2s"]
                
                output_dict = model(questions, max_new_tokens=512)
                output_texts = output_dict['generated_texts'] 
                for word1, word2, question, output_text, answer in zip(word1s, word2s, questions, output_texts, answers):
                    records.append({
                        'word1': word1,
                        'word2': word2,
                        'question': question,
                        'output_text': output_text,
                        'answer': answer,
                    })
                    
        df = pd.DataFrame(records)
    return df