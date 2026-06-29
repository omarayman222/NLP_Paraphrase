import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import warnings

warnings.filterwarnings("ignore")

# 1. Point strictly to the Phase 2 QQP model
model_path = "./final_paraphrase_model"
print(f"Loading Phase 2 (QQP) model from {model_path}...")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def get_paraphrase(sentence):
    text = "paraphrase: " + sentence + " </s>"
    
    inputs = tokenizer(
        text, 
        padding=True, 
        truncation=True,
        return_tensors="pt"
    ).to(device)

    
    # Phase 3: The Stable Math (Beam Search + N-Gram Banning)
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=128,
        num_beams=5,                 # The fix for random hallucinations
        no_repeat_ngram_size=2,      # The fix for exact copying
        repetition_penalty=1.5,
        early_stopping=True,
        num_return_sequences=3
    )

    results = []
    for output in outputs:
        line = tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        results.append(line)
        
    return results

if __name__ == "__main__":
    print("\n--- Phase 2: QQP Hallucination Generator ---")
    print("Type 'quit' to exit.")
    
    while True:
        # Prompting specifically for declarative statements to trigger the bug
        user_input = input("\nEnter a declarative sentence (e.g., 'i walked to the clinic'): ")
        if user_input.lower() == 'quit':
            break
        
        paraphrases = get_paraphrase(user_input)
        
        print(f"\nOriginal: {user_input}")
        for i, para in enumerate(paraphrases):
            print(f"Option {i+1}: {para}")