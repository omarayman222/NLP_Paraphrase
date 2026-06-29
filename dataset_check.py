from datasets import load_dataset
from transformers import AutoTokenizer

# 1. UPGRADE: The new "Brain"
model_name = "t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def prepare_data():
    print("Loading QQP dataset...")
    dataset = load_dataset("glue", "qqp")
    
    # Let's look at the new casual data!
    print(f"\nExample from QQP training set:\n{dataset['train'][0]}")
    
    def preprocess_function(examples):
        # Remember: QQP uses 'question1' and 'question2'
        inputs = ["paraphrase: " + str(doc) for doc in examples["question1"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")

        labels = tokenizer(text_target=[str(doc) for doc in examples["question2"]], max_length=128, truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("\nTokenizing dataset...")
    # We test it on a tiny subset just to make sure it doesn't crash
    small_check = dataset["train"].select(range(10))
    tokenized_dataset = small_check.map(preprocess_function, batched=True, remove_columns=small_check.column_names)
    
    return tokenized_dataset

if __name__ == "__main__":
    data = prepare_data()
    print("Success! The new QQP Pipeline is verified.")