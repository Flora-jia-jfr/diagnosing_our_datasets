import openai
from openai import OpenAI
import os
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import random
from config.config import OPENAI_API_KEY, ORGANIZATION_ID

random.seed(42)

INPUT_DIR = os.path.join('results(direct_answer)', 'cleaned_subset_results')
OUTPUT_DIR = os.path.join('results(direct_answer)', 'cleaned_subset_results_judged')

os.makedirs(OUTPUT_DIR, exist_ok=True)

class GPT4Judge(nn.Module):
    def __init__(self):
        super(GPT4Judge, self).__init__()
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        openai.organization = ORGANIZATION_ID

    def call_openai_api(self, input_text):
        try:
            response = self.client.chat.completions.create(
                model='gpt-4o-2024-11-20',
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a judge that decides if the generated output and the ground truth share the same main meaning when expanding an abbreviation in clinical or medical contexts. "
                            "You should check that expansions or definitions (if relevant) are provided instead of abbreviations alone. If the generation only provides abbreviations, it should be considered incorrect. "
                            "Minor differences in wording or extra text are acceptable, unless they change the main meaning. "
                            "If the generation lists multiple possible expansions (for example, 1., 2., 3., 4.), you should consider it correct only if the first item exactly matches the ground truth. "
                            "If the first item is not the same as the ground truth, you must return 'Incorrect'. "
                            "Return only 'Correct' or 'Incorrect'."
                        )
                    },
                    {"role": "user", "content": input_text},
                ],
                temperature=0.0,
                top_p=1,
                max_tokens=10
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return 'Error'

    def forward(self, sf, input_text, generated_output, ground_truth):
        if not sf or not input_text or not generated_output or not ground_truth:
            return 'Incomplete Data'  

        try:
            generated_output = generated_output.strip()
        except AttributeError as e:
            print(f"{generated_output}: {e}")

        prompt = (
            f"Input:\n{input_text}\n\n"
            f"Abbreviation:\n{sf}\n\n"
            f"Generated Output:\n{generated_output}\n\n"
            f"Ground Truth:\n{ground_truth}\n\n"
            f"Does the Generated Output has the meaning of the Ground Truth when expanding the abbreviation {sf} in the input text? Just judge by whether it contains, ignore any additional information or explanations."
            f"Respond only with 'Correct' or 'Incorrect'."
        )

        classification = self.call_openai_api(prompt)
        return classification


def process_csv_files(input_dir, output_dir, judge):
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]

    for csv_file in tqdm(csv_files, desc="Processing CSV files"):
        input_path = os.path.join(input_dir, csv_file)
        output_path = os.path.join(output_dir, csv_file)
        
        if os.path.exists(output_path):
            print(f"{output_path} Exists. Skipping...")
            continue

        try:
            df = pd.read_csv(input_path)
        except Exception as e:
            print(f"Failed to read {csv_file}: {e}")
            continue

        judgments = []

        for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc=f"Judging rows in {csv_file}", leave=False):
            sf = row.get('sf', '')
            input_text = row.get('input_text', '')
            generated_output = row.get('generated_output', '')
            ground_truth = row.get('ground_truth', '')

            judgement = judge.forward(sf, input_text, generated_output, ground_truth)
            judgments.append(judgement)

        df['judgement'] = judgments

        df = df[['sf', 'input_text', 'generated_output', 'ground_truth', 'judgement']]

        try:
            df.to_csv(output_path, index=False)
        except Exception as e:
            print(f"Failed to write {output_path}: {e}")

def main():
    judge = GPT4Judge()
    process_csv_files(INPUT_DIR, OUTPUT_DIR, judge)
    print("Judging completed. Judged files are saved in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()