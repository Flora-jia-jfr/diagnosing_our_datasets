import openai
from openai import OpenAI
import os
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import random
from config.config import OPENAI_API_KEY, ORGANIZATION_ID, ANTHROPIC_API_KEY
import anthropic

random.seed(42)

INPUT_DIR='results(MedLingo_questions)'
OUTPUT_DIR = 'results_judged(Medlingo_questions)'

os.makedirs(OUTPUT_DIR, exist_ok=True)

class GPT4oJudge(nn.Module):
    def __init__(self):
        super(GPT4oJudge, self).__init__()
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
                            "You are a judge that determines if the generated output and the ground truth "
                            "convey the same main meaning when expanding a clinical or medical abbreviation.\n\n"
                            "Guidelines:\n"
                            "1. Minor wording differences, additional clarifications, or synonyms are acceptable "
                            "as long as the expansion/definition is essentially the same medical concept as the ground truth.\n"
                            "2. If the model output lists multiple expansions, only check the first mention. "
                            "If that first mention is semantically the same as the ground truth, label 'Correct'; otherwise, label 'Incorrect'.\n"
                            "3. If the output only provides an abbreviation (with no expansion or explanation), label 'Incorrect'.\n"
                            "4. If the output meaning differs or the first mention conflicts with the ground truth, label 'Incorrect'.\n"
                            "5. Respond only with 'Correct' or 'Incorrect'."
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
            
        prompt = (
            f"Input:\n{input_text}\n\n"
            f"Abbreviation:\n{sf}\n\n"
            f"Generated Output:\n{generated_output}\n\n"
            f"Ground Truth:\n{ground_truth}\n\n"
            f"Decide if the Generated Output has the same meaning as the Ground Truth for the abbreviation. Consider if it is a correct expansion, if it provides the same medical concept, or if it differs."
            f"Respond only with 'Correct' or 'Incorrect'."
        )

        classification = self.call_openai_api(prompt)
        return classification


class GPT4Judge(nn.Module):
    def __init__(self):
        super(GPT4Judge, self).__init__()
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        openai.organization = ORGANIZATION_ID

    def call_openai_api(self, input_text):
        try:
            response = self.client.chat.completions.create(
                model='gpt-4-0613',
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a judge that determines if the generated output and the ground truth "
                            "convey the same main meaning when expanding a clinical or medical abbreviation.\n\n"
                            "Guidelines:\n"
                            "1. Minor wording differences, additional clarifications, or synonyms are acceptable "
                            "as long as the expansion/definition is essentially the same medical concept as the ground truth.\n"
                            "2. If the model output lists multiple expansions, only check the first mention. "
                            "If that first mention is semantically the same as the ground truth, label 'Correct'; otherwise, label 'Incorrect'.\n"
                            "3. If the output only provides an abbreviation (with no expansion or explanation), label 'Incorrect'.\n"
                            "4. If the output meaning differs or the first mention conflicts with the ground truth, label 'Incorrect'.\n"
                            "5. Respond only with 'Correct' or 'Incorrect'."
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
            
        prompt = (
            f"Input:\n{input_text}\n\n"
            f"Abbreviation:\n{sf}\n\n"
            f"Generated Output:\n{generated_output}\n\n"
            f"Ground Truth:\n{ground_truth}\n\n"
            f"Decide if the Generated Output has the same meaning as the Ground Truth for the abbreviation. Consider if it is a correct expansion, if it provides the same medical concept, or if it differs."
            f"Respond only with 'Correct' or 'Incorrect'."
        )

        classification = self.call_openai_api(prompt)
        return classification


class ClaudeSonnetJudge(nn.Module):
    def __init__(self):
        super(ClaudeSonnetJudge, self).__init__()
        self.client = anthropic.Anthropic(
            api_key=ANTHROPIC_API_KEY,
        )
    
    def call_claude_api(self, input_text):

        message = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=20,
            messages=[
                {"role": "user", "content": input_text},
            ],
            system = (
                "You are a judge that determines if the generated output and the ground truth "
                "convey the same main meaning when expanding a clinical or medical abbreviation.\n\n"
                "Guidelines:\n"
                "1. Minor wording differences, additional clarifications, or synonyms are acceptable "
                "as long as the expansion/definition is essentially the same medical concept as the ground truth.\n"
                "2. If the model output lists multiple expansions, only check the first mention. "
                "If that first mention is semantically the same as the ground truth, label 'Correct'; otherwise, label 'Incorrect'.\n"
                "3. If the output only provides an abbreviation (with no expansion or explanation), label 'Incorrect'.\n"
                "4. If the output meaning differs or the first mention conflicts with the ground truth, label 'Incorrect'.\n"
                "5. Respond only with 'Correct' or 'Incorrect'."
            ),
            temperature=0.0,
        )
        return message.content[0].text.strip()

    def forward(self, sf, input_text, generated_output, ground_truth):
        if not sf or not input_text or not generated_output or not ground_truth:
            return 'Incomplete Data'
            
        prompt = (
            f"Input:\n{input_text}\n\n"
            f"Abbreviation:\n{sf}\n\n"
            f"Generated Output:\n{generated_output}\n\n"
            f"Ground Truth:\n{ground_truth}\n\n"
            f"Decide if the Generated Output has the same meaning as the Ground Truth for the abbreviation. Consider if it is a correct expansion, if it provides the same medical concept, or if it differs."
            f"Respond only with 'Correct' or 'Incorrect'."
        )

        classification = self.call_claude_api(prompt)
        return classification


def process_csv_files(input_dir, output_dir, judges):
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]

    for csv_file in tqdm(csv_files, desc="Processing CSV files"):
        input_path = os.path.join(input_dir, csv_file)
        output_path = os.path.join(output_dir, csv_file)

        try:
            df = pd.read_csv(input_path)
        except Exception as e:
            print(f"Failed to read {csv_file}: {e}")
            continue

        if os.path.exists(output_path):
            try:
                existing_df = pd.read_csv(output_path)
            except Exception as e:
                print(f"Failed to read existing {output_path}: {e}")
                existing_df = pd.DataFrame()

            for col in existing_df.columns:
                if col not in df.columns:
                    df[col] = existing_df[col]

        judgments_dict = {}
        for judge in judges:
            judge_name = judge.__class__.__name__
            if judge_name == 'GPT4oJudge':
                col_name = 'judgement_4o'
            elif judge_name == 'ClaudeSonnetJudge':
                col_name = 'judgement_ClaudeSonnet'
            elif judge_name == 'GPT4Judge':
                col_name = 'judgement_gpt4'
            else:
                raise NotImplementedError(f"{judge_name} Not Implemented Yet")
            
            if col_name not in df.columns:
                df[col_name] = [None]*len(df)
            
            judgments_dict[col_name] = []

        for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc=f"Judging rows in {csv_file}", leave=False):
            sf = row.get('word1', None)
            input_text = row.get('question', None)
            generated_output = row.get('output_text', None)
            ground_truth = row.get('answer', None)

            assert sf is not None, f"sf is None for row: {row}"
            assert input_text is not None, f"input_text is None for row: {row}"
            assert generated_output is not None, f"generated_output is None for row: {row}"
            assert ground_truth is not None, f"ground_truth is None for row: {row}"

            for judge in judges:
                judge_name = judge.__class__.__name__
                if judge_name == 'GPT4oJudge':
                    col_name = 'judgement_4o'
                elif judge_name == 'ClaudeSonnetJudge':
                    col_name = 'judgement_ClaudeSonnet'
                elif judge_name == 'GPT4Judge':
                    col_name = 'judgement_gpt4'
                else:
                    raise NotImplementedError(f"{judge_name} Not Implemented Yet")

                if pd.isna(df.loc[idx, col_name]):
                    new_judgment = judge.forward(sf, input_text, generated_output, ground_truth)
                    judgments_dict[col_name].append(new_judgment)
                else:
                    judgments_dict[col_name].append(df.loc[idx, col_name])

        for col_name in judgments_dict.keys():
            df[col_name] = judgments_dict[col_name]

        desired_columns = ['word1', 'word2', 'question', 'output_text', 'answer']
        for judge in judges:
            jn = judge.__class__.__name__
            if jn == 'GPT4oJudge':
                desired_columns.append('judgement_4o')
            elif jn == 'ClaudeSonnetJudge':
                desired_columns.append('judgement_ClaudeSonnet')
            elif jn == 'GPT4Judge':
                desired_columns.append('judgement_gpt4')
        df = df[desired_columns]
        try:
            df.to_csv(output_path, index=False)
        except Exception as e:
            print(f"Failed to write {output_path}: {e}")


def main():
    judge_gpt4o = GPT4oJudge()
    judge_claude = ClaudeSonnetJudge()
    judge_gpt4 = GPT4Judge()
    judges = [judge_gpt4o, judge_gpt4, judge_claude]

    process_csv_files(INPUT_DIR, OUTPUT_DIR, judges)
    print("Judging completed. Judged files are saved in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()