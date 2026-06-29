import torch
import ast
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)

# 1. Back to the fast model (T5-Small)
model_name = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. The Bug-Proof Preprocessing Function
def preprocess_function(examples):
    inputs = ["paraphrase: " + str(doc) for doc in examples["text"]]
    
    targets = []
    for p in examples["paraphrases"]:
        try:
            # THE FIX: If Hugging Face gave us a string like "['hello']", turn it into a real list!
            if isinstance(p, str):
                real_list = ast.literal_eval(p)
                targets.append(str(real_list[0]))
            else:
                targets.append(str(p[0]))
        except Exception:
            # Failsafe: if a row is completely corrupted, just fall back to the string
            targets.append(str(p))

    model_inputs = tokenizer(
        inputs, max_length=128, truncation=True, padding="max_length"
    )
    labels = tokenizer(
        text_target=targets, max_length=128, truncation=True, padding="max_length"
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# 3. Load the Casual Dataset
print("Loading humarin/chatgpt-paraphrases dataset...")
dataset = load_dataset("humarin/chatgpt-paraphrases")

# 4. Subset for Speed (25,000 rows is plenty for T5-small)
print("Subsetting data to ensure it finishes FAST...")
small_train = dataset["train"].shuffle(seed=42).select(range(25000))
train_test_split = small_train.train_test_split(test_size=0.1)

print("Tokenizing dataset... (Parsing strings to real lists)")
tokenized_train = train_test_split["train"].map(preprocess_function, batched=True, remove_columns=train_test_split["train"].column_names)
tokenized_eval = train_test_split["test"].map(preprocess_function, batched=True, remove_columns=train_test_split["test"].column_names)

# 5. Speed-Optimized Training Arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./fast_chatgpt_model", 
    eval_strategy="epoch",            
    learning_rate=5e-5,               # Slightly higher learning rate for a smaller model
    per_device_train_batch_size=16,   # Increased to 16 because t5-small is tiny!
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=3,               
    predict_with_generate=True,
    fp16=True,                        # Maximize GPU speed
    push_to_hub=False,
    logging_steps=50,
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    processing_class=tokenizer,       
    data_collator=data_collator,
)

print("\n--- Starting High-Speed Training on T5-Small ---")
trainer.train()

print("\nSaving the fast model...")
model.save_pretrained("./fast_chatgpt_model")
tokenizer.save_pretrained("./fast_chatgpt_model")
print("Training complete! Ready for inference.")