import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)

# 1. UPGRADE: The "Brain" is now t5-base (220 Million Parameters)
model_name = "t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. UPGRADE: Preprocessing for QQP (Quora Questions)
def preprocess_function(examples):
    # QQP uses 'question1' and 'question2' instead of 'sentence1'
    # We cast to string just in case any Quora users left a question blank
    inputs = ["paraphrase: " + str(doc) for doc in examples["question1"]]
    
    model_inputs = tokenizer(
        inputs, 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    )

    labels = tokenizer(
        text_target=[str(doc) for doc in examples["question2"]], 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# 3. UPGRADE: The "Textbook" is now QQP (Casual Internet Language)
print("Loading QQP dataset...")
dataset = load_dataset("glue", "qqp")

# 4. UPGRADE: Subsetting the Data
# QQP is massive (364k rows). We select a random 25,000 so training takes ~30 mins instead of 3 days.
print("Subsetting data to save time...")
small_train = dataset["train"].shuffle(seed=42).select(range(25000))
small_eval = dataset["validation"].shuffle(seed=42).select(range(2500))

print("Tokenizing dataset...")
tokenized_train = small_train.map(preprocess_function, batched=True, remove_columns=small_train.column_names)
tokenized_eval = small_eval.map(preprocess_function, batched=True, remove_columns=small_eval.column_names)

# 5. UPGRADE: Heavy-Duty Training Arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./paraphrase_results",
    eval_strategy="epoch",            
    learning_rate=3e-5,
    per_device_train_batch_size=4,    # Lowered to 4 because t5-base is HUGE
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,    # Simulates a batch size of 16 without blowing up your VRAM
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=3,               # Lowered to 3 epochs because 25k rows is plenty
    predict_with_generate=True,
    fp16=True,                        # Crucial for fast GPU training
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

print("\n--- Starting High-Power Training on GPU ---")
trainer.train(resume_from_checkpoint=True)

print("\nSaving the upgraded model...")
model.save_pretrained("./final_paraphrase_model")
tokenizer.save_pretrained("./final_paraphrase_model")
print("Training complete! Your smart model is saved.")