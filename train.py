from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

from peft import (
    LoraConfig,
    get_peft_model
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="mps"
)

dataset = load_dataset(
    "json",
    data_files="data/alpaca_data.json"
)

dataset = dataset["train"].select(range(1000))

def format_prompt(example):

    instruction = example["instruction"]
    input_text = example["input"]
    output = example["output"]

    prompt = f"""
### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}
"""

    return {"text": prompt}

dataset = dataset.map(format_prompt)

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=512
    )

dataset = dataset.map(tokenize)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(
    model,
    lora_config
)

training_args = TrainingArguments(
    output_dir="./outputs/qwen-lora",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    logging_steps=10,
    save_steps=100,
    learning_rate=2e-4,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(
        tokenizer,
        mlm=False
    )
)

trainer.train()

trainer.save_model(
    "./outputs/qwen-lora"
)