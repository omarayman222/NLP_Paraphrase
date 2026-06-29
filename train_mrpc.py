import os
import numpy as np
from datasets import load_dataset, load_metric
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)

# 1. Configuration
MODEL_NAME = "t5-small"
DATASET_NAME = "glue"
SUBSET_NAME = "mrpc" # Microsoft Research Paraphrase Corpus

# 2. Load Dataset & Metric
dataset = load_dataset(DATASET_NAME, SUBSET_NAME)
metric = load_metric("glue", "mrpc")

# 3. Preprocessing
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    # T5 requires the "paraphrase: " prefix to trigger the correct task
    inputs = ["paraphrase: " + sent for sent in examples["sentence1"]]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")

    # Setup the detector (the target paraphrase)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples["sentence2"], max_length=128, truncation=True, padding="max_length")

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = dataset.map(preprocess_function, batched=True)

# 4. Model & Trainer Setup
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    
    # Replace -100 in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    return result

# 5. Training Arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./t5_mrpc_results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=5,
    predict_with_generate=True, # Required for Seq2Seq evaluation
    fp16=True, # Set to False if you don't have an NVIDIA GPU
    push_to_hub=False,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 6. Execute Training
print("Starting training on MRPC...")
trainer.train()

# 7. Save the baseline model
model.save_pretrained("./t5_mrpc_baseline")
tokenizer.save_pretrained("./t5_mrpc_baseline")
print("Phase 1 model saved to ./t5_mrpc_baseline")