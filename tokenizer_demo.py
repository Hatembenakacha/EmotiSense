from datasets import load_dataset
from transformers import AutoTokenizer

DATASET_ID = "dair-ai/emotion"

dataset = load_dataset(DATASET_ID)

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

text = dataset["train"][0]["text"]

print(f"Original text: {text}")

tokens = tokenizer.tokenize(text)

print(f"Tokens: {tokens}")

encoded = tokenizer(text)

print(f"Encoded input: {encoded}")

tokens_with_special = tokenizer.convert_ids_to_tokens(
    encoded["input_ids"]
)

print(f"Tokens with special tokens: {tokens_with_special}")

decoded = tokenizer.decode(encoded["input_ids"])

print(f"Decoded text: {decoded}")