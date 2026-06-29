import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Path to your Phase 1 trained model
MODEL_PATH = "./t5_mrpc_baseline"

print("Loading Phase 1 MRPC Baseline Model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
except Exception as e:
    print(f"Error loading model from {MODEL_PATH}. Did you run the training script first?")
    print(e)
    exit()

# Move model to GPU if available for rapid inference
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("\n--- Phase 1 Paraphrase Generator (T5-Small + MRPC Baseline) ---")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("Enter a casual sentence: ")
    if user_input.lower() == 'quit':
        print("Exiting baseline inference loop.")
        break
        
    if not user_input.strip():
        continue

    # T5 requires the exact task prefix used during model training
    text = "paraphrase: " + user_input

    # Tokenize input data
    inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True).to(device)

    # 2. Phase 1 Generation Block (The "Flawed" Setup)
    # High repetition penalty + sampling forces cross-lingual translation hulls
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=128,
        
        # Enable random sampling
        do_sample=True,
        temperature=0.7,
        
        # The exact parameter that triggered the German syntax hack
        repetition_penalty=1.2, 
        
        num_return_sequences=3
    )

    # 3. Print Results
    print(f"\nOriginal: {user_input}")
    for i, output in enumerate(outputs):
        decoded_output = tokenizer.decode(output, skip_special_tokens=True)
        print(f"Option {i+1}: {decoded_output}")
    print("-" * 60 + "\n")