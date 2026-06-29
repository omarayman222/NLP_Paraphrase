import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import warnings

warnings.filterwarnings("ignore")

# --- THE ONLY THING THAT CHANGED ---
# Pointing to the NEW folder you created for the ChatGPT dataset
model_path = "./ultimate_paraphrase_model" 
print("Loading the ultimate casual model into memory...")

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

    # Using the stable Beam Search logic we perfected earlier
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=128,
        num_beams=5,
        num_return_sequences=3,
        no_repeat_ngram_size=2,      # Prevents copying your sentence perfectly
        repetition_penalty=1.5,
        early_stopping=True
    )

    results = []
    for output in outputs:
        line = tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        results.append(line)
        
    return results

if __name__ == "__main__":
    print("\n--- Ultimate Paraphrase Generator (T5-Base + ChatGPT Data) ---")
    print("Type 'quit' to exit.")
    
    while True:
        user_input = input("\nEnter a sentence: ")
        if user_input.lower() == 'quit':
            break
        
        paraphrases = get_paraphrase(user_input)
        
        print(f"\nOriginal: {user_input}")
        for i, para in enumerate(paraphrases):
            print(f"Option {i+1}: {para}")