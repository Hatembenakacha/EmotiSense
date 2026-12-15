from datasets import load_dataset
from transformers import AutoTokenizer


DATASET_ID = "dair-ai/emotion"

dataset = load_dataset(DATASET_ID)

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

texts = [
    dataset["train"][0]["text"],
    dataset["train"][1]["text"],
    dataset["train"][2]["text"]
]


for text in texts:
    print("-", text)


encoded_without_padding = tokenizer(
    texts,
    padding=False,
    truncation=False
)

print(f"Encoded input without padding: {encoded_without_padding}")



for ids in encoded_without_padding["input_ids"]:
    print(len(ids))


encoded_with_padding = tokenizer(
    texts,
    padding=True,
    truncation=False
)


print(f"Encoded input with padding: {encoded_with_padding}")

for ids in encoded_with_padding["input_ids"]:
    print(len(ids))



for mask in encoded_with_padding["attention_mask"]:
    print(mask)

encoded_final = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=12
)


print(f"Encoded input with padding and truncation: {encoded_final}")

for ids in encoded_final["input_ids"]:
    print(len(ids))


