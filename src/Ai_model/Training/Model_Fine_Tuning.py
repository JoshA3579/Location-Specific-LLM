import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # dynamic memory allocation for cuda on the GPU, need to research!!!
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig
import transformers
from datasets import load_dataset
import torch
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb
import json
###Parameters that need changing for each dataset:###
examples = {
    "Title": ["Dish Name"],
    "Cleaned_Ingredients": ["List of Ingredients"],
    "Instructions":["Step by Step Instructions"]
}

dataFiles = {
    "train": "src/Data/Training Data/recipe-ngl-llama2-train.json",
    "test": "src/Data/Training Data/recipe-ngl-llama2-test.json"
    }
dataset = load_dataset("json", data_files=dataFiles)

###General Code:###
def tokenizeFunc(examples): # converts raw text to a token sequence (Example dosent matter)
    # needs to be variable based on the column values
    # note to self: dont put a print in here (crashes :/)



    texts = [
        f"### Title & Ingredients:\n{title}\n\nIngredients:\n{ingredients}\n\n### Instructions:\n{directions}"
        for title, ingredients, directions in zip(
            examples["title"],
            examples["ingredients"],
            examples["directions"],
        )
    ] # zip to combine the 3 seperate columns
    tokenized = tokenizer( # words to numbers
        texts,
        padding="max_length",
        truncation=True,
        max_length=256 # reduced from 512 due to speed
    )
    # Add labels for causal language modeling
    tokenized["labels"] = tokenized["input_ids"].copy() # labels are the same as input ids in this case, causes an error otherwise
    return tokenized

print("tokenizer works")
modelName = "meta-llama/Llama-3.2-3B-Instruct"

# Load & tokenize the dataset

dataset["test"] = dataset["test"].select(range(500))
dataset["train"] = dataset["train"].select(range(min(20000, len(dataset["train"])))) # 30k limiting factor (so it won't ake 5 working days to finish)
print("Train size:", len(dataset["train"]))

#dataset["test"] = dataset["test"].select(range(min(2000, len(dataset["test"])))) # MAUAL EVAL


tokenizer = AutoTokenizer.from_pretrained(modelName) # loads tokenizer
tokenizer.pad_token = tokenizer.eos_token 
tokenDataset = dataset.map(tokenizeFunc, batched=True) # converts the dataset into the right format for the model (needs more space to do this)
print("### Dataset Loaded ###")
# Data innit
nf4Config = BitsAndBytesConfig( # 4-bit Quantization:
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
#model_double_quant = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=double_quant_config) # 2nd quantization, saving around 0.4bits per parameter (use if running into more memory issues)
#Loading the model:
model = AutoModelForCausalLM.from_pretrained(
    modelName,
    quantization_config=nf4Config,
    device_map="auto",
    offload_folder="src/Ai_model/offload",
    offload_state_dict=True,
    max_memory={"0":"5200MB", "cpu":"32GB"} if torch.cuda.is_available() else None,
)
print("### Model Loaded ###")

#LoRA config:
LoraCon = LoraConfig(
    r=8,
    lora_alpha=16, # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj","v_proj"],
)

torch.cuda.empty_cache()
model.enable_input_require_grads()

model = get_peft_model(model,LoraCon)
model.config.use_cache = False  # Disable cache for gradient checkpointing, generate a minior incompatability error if true, also only useful with inferencing
model.print_trainable_parameters()
print("### LoRA Config Done ###")

trainingArgs = TrainingArguments(
    output_dir="./results/Recipes-2",
    logging_dir="./logs", # training progress tracking
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_checkpointing=True,
    gradient_accumulation_steps=4,
    weight_decay=0.01,
    eval_strategy="steps",
    eval_steps=5000,
    save_strategy="epoch",
    logging_steps=1000,
    num_train_epochs=1,
    fp16=True,
    push_to_hub=False,
    dataloader_num_workers=2,
    report_to="none",
)

# Finetuning (via the trainer class):
trainer = Trainer( #  the training engine, handling training loop, eval, checkpointing, etc...
    model=model,
    args=trainingArgs,
    train_dataset=tokenDataset["train"],
    eval_dataset=tokenDataset["test"],
)
print("### Right before trainer.train()! ###")
trainer.train()
print("### Trained!!!")