import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import numpy as np

class LLaMA3_70B_Instruct(nn.Module):
    def __init__(self):
        super(LLaMA3_70B_Instruct, self).__init__()

        self.handles_device = True
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.3-70B-Instruct"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        
        self.model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.3-70B-Instruct",
            device_map="auto"
        )
        
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        
        self.max_new_tokens = None

    def forward(self, input_text, max_new_tokens=30, num_return_sequences=1, **generation_kwargs):
        self.max_new_tokens = max_new_tokens

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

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
        
        logits = outputs.scores

        generated_texts = self.tokenizer.batch_decode(
            outputs.sequences[:, inputs["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )

        return {
            "generated_texts": generated_texts,
            "logits": logits,
        }