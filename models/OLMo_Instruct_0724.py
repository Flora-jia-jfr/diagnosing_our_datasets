from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class OLMo_Instruct_0724(nn.Module):
    def __init__(self):
        super(OLMo_Instruct_0724, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-7B-0724-Instruct-hf", trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained("allenai/OLMo-7B-0724-Instruct-hf", trust_remote_code=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_new_tokens = None

    def forward(self, input_text, max_new_tokens=10, num_return_sequences=1, **generation_kwargs):
        
        self.max_new_tokens = max_new_tokens

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        generation_config = {
            'max_new_tokens': max_new_tokens,
            'num_return_sequences': num_return_sequences,
            'return_dict_in_generate': True,
            'output_scores': True,
            'do_sample': False,
        }
        
        generation_config.update(generation_kwargs)
        
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **generation_config
        )

        generated_texts = self.tokenizer.batch_decode(outputs.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        return {
            "generated_texts": generated_texts,
            "sequences": outputs.sequences[:, inputs["input_ids"].shape[1]:],
            "logits": outputs.scores
        }