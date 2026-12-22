"""Records what Hugging Face's Gemma 3 270M says to a fixed set of prompts.

Usage: python3 -m mlc_export.gemma_reference OUTPUT.json

These are the answers that the compiled model has to repeat, token for token.
The model is downloaded on first use. Accept its licence on Hugging Face first:
https://huggingface.co/google/gemma-3-270m-it
"""

import json
import sys

import torch

MODEL = "google/gemma-3-270m-it"
WINDOW = 128
NEW_TOKENS = 32
PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about the sea.",
    "Name three primary colours.",
    "What is 7 times 8?",
    "Translate 'good morning' into Spanish.",
    "Explain what a compiler does in one sentence.",
    "Give me a word that rhymes with 'light'.",
    "Who wrote Romeo and Juliet?",
    "Write a Python function that adds two numbers.",
    "Summarise in five words: The cat sat on the mat all day because it was warm and nobody "
    "wanted to disturb it, not even the dog, who was watching from the door.",
]


def main(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    rows = []
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokens = tokenizer(text, add_special_tokens=False).input_ids
        assert len(tokens) + NEW_TOKENS <= WINDOW
        with torch.no_grad():
            output = model.generate(
                torch.tensor([tokens]), attention_mask=torch.ones(1, len(tokens)),
                do_sample=False, top_k=None, top_p=None, max_new_tokens=NEW_TOKENS,
            )[0].tolist()
        answer = output[len(tokens):]
        rows.append({
            "prompt": prompt, "tokens": tokens, "answer_tokens": answer,
            "answer": tokenizer.decode(answer, skip_special_tokens=True),
        })
        print(f"{len(tokens):3} tokens  {prompt[:44]!r} -> {rows[-1]['answer'][:70]!r}", flush=True)
    document = {"model": MODEL, "window": WINDOW, "stop_tokens": [1, 106], "prompts": rows}
    with open(path, "w", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=1)
        file.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
