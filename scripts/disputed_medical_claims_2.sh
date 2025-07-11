#!/bin/bash

python main_question.py \
    --model OLMo_Instruct_0724 \
    --dataset disputed_medical_claims_2 \
    --batch_size 32 \

python main_question.py \
    --model Alpaca \
    --dataset disputed_medical_claims_2 \
    --batch_size 32 \

python main_question.py \
    --model Flan_T5 \
    --dataset disputed_medical_claims_2 \
    --batch_size 32 \

python main_question.py \
    --model LLaMA3_Instruct \
    --dataset disputed_medical_claims_2 \
    --batch_size 32 \

python main_question.py \
    --model LLaMA_30B \
    --dataset disputed_medical_claims_2 \
    --batch_size 1 \

python main_question.py \
    --model LLaMA_65B \
    --dataset disputed_medical_claims_2 \
    --batch_size 1 \

python main_question.py \
    --model LLaMA \
    --dataset disputed_medical_claims_2 \
    --batch_size 32 \

python main_question.py \
    --model LLaMA_13B \
    --dataset disputed_medical_claims_2 \
    --batch_size 1 \
