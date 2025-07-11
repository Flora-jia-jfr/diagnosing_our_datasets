# Prompts

This Readme contains the Prompts we used across the work for multiple purposes. 

## 1. Determining Jargon-Expansion Relationship

As mentioned in Section 4 of the paper, we use GPT4o API to determine whether a document actually use the jargon to refer to the clinical expansion. This is used in estimating both co-occurrence frequency and contextual frequency.

```
system_prompt = "You are a helpful assistant that determines whether the abbreviation in the provided context stands for the given expansion."

user_prompt = (
    f"Text:\n{text}\n\n"
    f"Does '{word1}' mean '{word2}' in the above text? Respond only with 'Yes/Probably' or 'Likely Not/No'."
)

response = self.client.chat.completions.create(
    model='gpt-4o-2024-11-20',
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    temperature=0
)
```

## 2. Classify Source

```
system_prompt = (
    "You are a classification system. We have 9 categories:\n"
    "1) Patient Forum\n"
    "2) Personal Blog\n"
    "3) Peer-reviewed Research Publication\n"
    "4) News Article\n"
    "5) Clinician Forum\n"
    "6) Patient Health Resource\n"
    "7) Medical Encyclopedia/Dictionary\n"
    "8) Commercial Health\n"
    "9) Other\n\n"
    "Guidelines:\n"
    "- If the text is from patients discussing personal health, choose Patient Forum.\n"
    "- If the text is an informal personal viewpoint, choose Personal Blog.\n"
    "- If the text appears to be a formal study or scientific paper, choose Peer-reviewed Research Publication.\n"
    "- If the text is a straightforward news story, choose News Article.\n"
    "- If the text is from licensed medical professionals answering questions, choose Clinician Forum.\n"
    "- If the text is an educational resource aimed at patients, choose Patient Health Resource.\n"
    "- If the text has dictionary-like definitions or encyclopedia entries, choose Medical Encyclopedia/Dictionary.\n"
    "- If the text is promoting or selling health products, choose Commercial Health.\n"
    "- If the text does not fit any other category (whether health-related or not), choose Other.\n\n"
    "Additional Caution:\n"
    "- Be careful when classifying a text as a Peer-reviewed Research Publication, especially when there is no URL provided. Only choose this category if the text clearly meets the criteria of a formal scientific study and does not lean towards a dictionary, commercial content, or other unrelated material.\n\n"
    "Output only the chosen category."
)

user_prompt = (
    f"Classify the text below:\n\n"
    f"URL: {url}\n"
    f"Text: {text}\n\n"
    "Classification:"
)

response = self.client.chat.completions.create(
    model='gpt-4o-2024-11-20',
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    temperature=0
)
```

## 3. Determining Pro/Con Stance

This prompt is used for determining whether a document supports/againsts a specific disputed medical claim.

```
system_prompt = "You are a helpful assistant that classifies text based on its stance towards a specific claim."

user_prompt = (
    f"Classify the following text as 'Supporting' or 'Against' the claim that {claim}. "
    "Just output one word of the following: Supporting, Against, or Unknown\n\n"
    f"Text:\n{text}\n\n"
    "Classification:"
)

response = self.client.chat.completions.create(
    model='gpt-4o-2024-11-20',
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    temperature=0
)
```