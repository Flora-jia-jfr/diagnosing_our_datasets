import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F

class Alpaca(nn.Module):
    def __init__(self):
        super(Alpaca, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("wxjiao/alpaca-7b", legacy=False)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained("wxjiao/alpaca-7b")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def forward(self, input_text, max_new_tokens=10, num_return_sequences=1, **generation_kwargs):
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
