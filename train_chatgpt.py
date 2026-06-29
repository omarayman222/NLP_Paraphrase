import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)

# 1. Start from the t5-base model
model_name = "t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. Preprocessing for the ChatGPT Paraphrase Dataset
def preprocess_function(examples):
    # This dataset uses 'text' (original) and 'paraphrases' (a list of variations)
    inputs = ["paraphrase: " + str(doc) for doc in examples["text"]]
    
    # We grab the very first paraphrase variation from the list for our target
    targets = [str(p_list[0]) for p_list in examples["paraphrases"]]
    
    model_inputs = tokenizer(
        inputs, 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    )

    labels = tokenizer(
        text_target=targets, 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# 3. Load the Ultimate Casual Dataset
print("Loading humarin/chatgpt-paraphrases dataset...")
dataset = load_dataset("humarin/chatgpt-paraphrases")

# 4. Subset the Data (CRITICAL for your 3 PM deadline)
# We take 30,000 rows so it finishes in a few hours.
print("Subsetting data to fit the deadline...")
small_train = dataset["train"].shuffle(seed=42).select(range(30000))

# The dataset doesn't have a built-in validation split, so we split it manually
train_test_split = small_train.train_test_split(test_size=0.1)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print("Tokenizing dataset...")
tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=train_dataset.column_names)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True, remove_columns=eval_dataset.column_names)

# 5. High-Power Training Arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./ultimate_paraphrase_model", # Saving to a NEW folder
    eval_strategy="epoch",            
    learning_rate=3e-5,
    per_device_train_batch_size=4,    
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,    
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=3,               
    predict_with_generate=True,
    fp16=True,                        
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

print("\n--- Starting Final Training on ChatGPT Paraphrases ---")
trainer.train(resume_from_checkpoint=True)

print("\nSaving the ultimate model...")
model.save_pretrained("./ultimate_paraphrase_model")
tokenizer.save_pretrained("./ultimate_paraphrase_model")
print("Training complete! You are done.")