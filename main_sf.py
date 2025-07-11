'''
    For CASI Dataset
    This file aims to iterate around multiple dataloaders each with the same sf
'''
import torch
from torch.utils.data import DataLoader
from data.dataloader import create_dataloaders, create_dataloaders_by_sf
from models.Flan_T5 import Flan_T5
from models.LLaMA import LLaMA
from models.LLaMA_13B import LLaMA_13B
from models.LLaMA_30B import LLaMA_30B
from models.LLaMA_65B import LLaMA_65B
from models.LLaMA3_Instruct import LLaMA3_Instruct
from models.LLaMA3_70B_Instruct import LLaMA3_70B_Instruct
from models.OLMo_Instruct_0724 import OLMo_Instruct_0724
from models.Alpaca import Alpaca
from utils.evaluate import generate_evaluate_results
import argparse
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description='Zero-shot evaluation pipeline')
    parser.add_argument('--dataset', type=str, required=True, choices=['casi_cleaned_subset'], default='casi_cleaned_subset', help='Dataset to use')
    parser.add_argument('--dataset_sf', type=str, required=True, default='AB')
    parser.add_argument('--model', type=str, required=True, choices=['Flan_T5', 'LLaMA', 'LLaMA_13B', 'LLaMA_30B', 'LLaMA_65B', 'LLaMA3', 'LLaMA3_Instruct', 'LLaMA3_70B_Instruct', 'OLMo_Instruct_0724', 'Alpaca'], default='Alpaca', help='Model to evaluate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--input_type', type=str, choices=['direct_answer'], default='direct_answer', help='Data input type')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to run on')
    args = parser.parse_args()


    if args.dataset == 'casi_cleaned_subset':
        dataset_csv_dir = 'datasets/casi/cleaned_dataset_subset'
    else:
        raise NotImplementedError(f"{args.dataset} not implemented")
    dataset_csv = os.path.join(dataset_csv_dir, f"cleaned_dataset_{args.dataset_sf}.csv")

    train_dataloader, val_dataloader = create_dataloaders(dataset_csv, args, batch_size=args.batch_size, train_split=0.0)

    # Evaluate the model
    subset_str = "subset_" if 'subset' in args.dataset  else ""
    save_dir = f"results({args.input_type})"

    if args.dataset == 'casi_cleaned_subset':
        save_dir = os.path.join(save_dir, "cleaned_subset_results")

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, f"{args.dataset}_{args.dataset_sf}_{args.model}_{subset_str}results.csv")

    if os.path.exists(save_path):
        print(f"{save_path} already exists.")
        return
    
    if args.model == 'Flan_T5':
        model = Flan_T5()
    elif args.model == 'LLaMA':
        model = LLaMA()
    elif args.model == 'LLaMA_13B':
        model = LLaMA_13B()
    elif args.model == 'LLaMA_30B':
        model = LLaMA_30B()
    elif args.model == 'LLaMA_65B':
        model = LLaMA_65B()
    elif args.model == 'LLaMA3':
        model = LLaMA3()
    elif args.model == 'LLaMA3_Instruct':
        model = LLaMA3_Instruct()
    elif args.model == 'LLaMA3_70B_Instruct':
        model = LLaMA3_70B_Instruct()
    elif args.model == 'OLMo_Instruct_0724':
        model = OLMo_Instruct_0724()
    elif args.model == 'Alpaca':
        model = Alpaca()
    else:
        raise NotImplementedError(f"Model {args.model} not implemented")
    
    if model is not None:
        if not getattr(model, 'handles_device', False):
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
        else:
            print(f"Model {args.model} handles its own device placement.")
    else:
        print("Selected model does not require device placement.")
        
    df = generate_evaluate_results(model, val_dataloader, args, save_path=save_path)
    df.to_csv(save_path)
    print(f"Results saved to {save_path}")


if __name__ == '__main__':
    main()
