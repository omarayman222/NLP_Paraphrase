import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import warnings

warnings.filterwarnings("ignore")

# 1. Pointing to your final, successful model!
model_path = "./fast_chatgpt_model" 
print(f"Loading the Ultimate Casual Model from {model_path}...")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def get_paraphrase(sentence):
    # T5 requires the task prefix to know what to do
    text = "paraphrase: " + sentence + " </s>"
    
    inputs = tokenizer(
        text, 
        padding=True, 
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # 2. The Master Generation Math
    # We keep the Beam Search and N-Gram penalties to prevent copying
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=128,
        num_beams=5,                 # Stable, logical evaluation
        no_repeat_ngram_size=2,      # Physically prevents copying the input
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
    print("\n--- Final Paraphrase Generator (T5-Small + ChatGPT Data) ---")
    print("Type 'quit' to exit.")
    
    while True:
        user_input = input("\nEnter a casual sentence: ")
        if user_input.lower() == 'quit':
            break
        
        paraphrases = get_paraphrase(user_input)
        
        print(f"\nOriginal: {user_input}")
        for i, para in enumerate(paraphrases):
            print(f"Option {i+1}: {para}")