import torch
from torch.utils.data import DataLoader
from data.dataloader import create_dataloaders
from models.Flan_T5 import Flan_T5
from models.LLaMA import LLaMA
from models.LLaMA_13B import LLaMA_13B
from models.LLaMA_30B import LLaMA_30B
from models.LLaMA_65B import LLaMA_65B
from models.LLaMA3_Instruct import LLaMA3_Instruct
from models.LLaMA3_70B_Instruct import LLaMA3_70B_Instruct
from models.OLMo_Instruct_0724 import OLMo_Instruct_0724
from models.Alpaca import Alpaca

from utils.evaluate import generate_evaluate_results_self_created_questions
import argparse
import os


def main():
    # Argument parser to allow easy model/dataset selection
    parser = argparse.ArgumentParser(description='One-shot evaluation pipeline')
    parser.add_argument('--dataset', type=str, required=True, choices=['MedLingo_questions', 'disputed_medical_claims_1', 'disputed_medical_claims_2'], default='MedLingo_questions', help='Dataset to use')
    parser.add_argument('--model', type=str, required=True, choices=['Flan_T5', 'LLaMA','LLaMA_13B', 'LLaMA_30B', 'LLaMA_65B', 'LLaMA3', 'LLaMA3_Instruct', 'OLMo_Instruct_0724', 'Alpaca', 'LLaMA3_70B_Instruct'], default='Alpaca', help='Model to evaluate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to run on')
    args = parser.parse_args()

    if args.dataset == 'MedLingo_questions':
        dataset_csv = "datasets/MedLingo/questions.csv"
    elif args.dataset == 'disputed_medical_claims_1':
        dataset_csv = "datasets/disputed_medical_claims/questions.csv"
    elif args.dataset == 'disputed_medical_claims_2':
        dataset_csv = "datasets/disputed_medical_claims/questions_2.csv"
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not implemented")

    train_dataloader, val_dataloader = create_dataloaders(dataset_csv, args, batch_size=args.batch_size, train_split=0.0)

    save_dir = f"results({args.dataset})"

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_path = os.path.join(save_dir, f"{args.dataset}_{args.model}_results.csv")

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
    elif args.model == 'ClaudeSonnet':
        model = ClaudeSonnet()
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
    
    df = generate_evaluate_results_self_created_questions(model, val_dataloader, args, save_path=save_path)
    df.to_csv(save_path)
    print(f"Results saved to {save_path}")

if __name__ == '__main__':
    main()
