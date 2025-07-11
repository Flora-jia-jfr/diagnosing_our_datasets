from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import torch.nn as nn
import torch.nn.functional as F


class Flan_T5(nn.Module):
    def __init__(self):
        super(Flan_T5, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-xxl")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-xxl")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_new_tokens = None

    def forward(self, input_text, max_new_tokens=10, num_return_sequences=1, **generation_kwargs):
        self.max_new_tokens = max_new_tokens
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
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

        logits = outputs.scores

        generated_texts = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)

        return {
            "generated_texts": generated_texts,
            "sequences": outputs.sequences,
            "logits": logits
        }