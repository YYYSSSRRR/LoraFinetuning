import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# -------------------
# Base Model
# -------------------

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

# -------------------
# LoRA Model
# -------------------

lora_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

lora_model = PeftModel.from_pretrained(
    lora_model,
    "./outputs/qwen-lora"
)

# -------------------
# 测试指令
# -------------------

test_prompts = [
    "请解释什么是机器学习",
    "什么是过拟合",
    "请将 hello world 翻译成中文",
    "解释二分查找算法",
]

# -------------------
# 推理函数
# -------------------

def generate(model, prompt):

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

# -------------------
# 对比
# -------------------

with open("results/output_comparison.md", "w") as f:

    for prompt in test_prompts:

        base_output = generate(base_model, prompt)

        lora_output = generate(lora_model, prompt)

        f.write(f"# Instruction\n")

        f.write(prompt + "\n\n")

        f.write("## Base Model\n")

        f.write(base_output + "\n\n")

        f.write("## Fine-tuned Model\n")

        f.write(lora_output + "\n\n")

        f.write("---\n\n")