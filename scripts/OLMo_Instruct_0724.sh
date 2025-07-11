#!/bin/bash

dataset_list=('AB' 'AC' 'ALD' 'AMA' 'ASA' 'AV' 'AVR' 'BAL' 'BM' 'BMP' 'C&S' 'CA' 'CDI' 'CEA' 'CR' 'CTA' 'CVA' 'CVP' 'CVS' 'DC' 'DIP' 'DM' 'DT' 'EC' 'ER' 'ES' 'ET' 'FSH' 'GT' 'IA' 'IB' 'IM' 'IR' 'IVF' 'LA' 'LE' 'MOM' 'MP' 'MR' 'MS' 'MSSA' 'NAD' 'NP' 'OP' 'OTC' 'PA' 'PAC' 'PCP' 'PD' 'PDA' 'PE' 'PM' 'PR' 'PT' 'RA' 'RT' 'SA' 'SBP' 'SMA' 'US' 'VAD' 'VBG')

echo "Running for OLMo_Instruct_0724"
for dataset in "${dataset_list[@]}"
do
    python main_sf.py \
        --model OLMo_Instruct_0724 \
        --dataset casi_cleaned_subset \
        --dataset_sf "$dataset" \
        --batch_size 32 \
        --input_type direct_answer
done
