#!/bin/bash

python main_question.py \
    --model Alpaca \
    --dataset MedLingo_questions \
    --batch_size 32 \

python main_question.py \
    --model LLaMA_65B \
    --dataset MedLingo_questions \
    --batch_size 8 \

python main_question.py \
    --model LLaMA3_1_70B_Instruct \
    --dataset MedLingo_questions \
    --batch_size 8 \

python main_question.py \
    --model LLaMA3_70B_Instruct \
    --dataset MedLingo_questions \
    --batch_size 8 \

python main_question.py \
    --model LLaMA_30B \
    --dataset MedLingo_questions \
    --batch_size 8 \

python main_question.py \
    --model LLaMA \
    --dataset MedLingo_questions \
    --batch_size 32 \

python main_question.py \
    --model LLaMA_13B \
    --dataset MedLingo_questions \
    --batch_size 8 \

python main_question.py \
    --model OLMo_Instruct_0724 \
    --dataset MedLingo_questions \
    --batch_size 32 \

python main_question.py \
    --model Flan_T5 \
    --dataset MedLingo_questions \
    --batch_size 32 \

python main_question.py \
    --model LLaMA3_Instruct \
    --dataset MedLingo_questions \
    --batch_size 32 \
