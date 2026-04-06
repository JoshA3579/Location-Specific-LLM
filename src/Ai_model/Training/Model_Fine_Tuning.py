import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # dynamic memory allocation for cuda on the GPU, need to research!!!
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig
import datasets
from datasets import load_dataset, Value
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
###Parameters that need changing for each dataset:###
modelName = "meta-llama/Llama-3.2-3B-Instruct"

examples = {
    "title": ["Dish Name"],
    "cleaned_Ingredients": ["List of Ingredients"],
    "instructions":["Step by Step Instructions"]
}

dataFile = "src/Data/Training Data/Recipes/kaggle_food_recipes-train.json",

###General Code:###
def tokenizeFunc(examples): # text to tokens
    #print(f"examples: {examples}")
    
    allColumns = list(examples.keys())
    blacklist = ["id","url","timestamp","author_id", "license"]
    validColumns = []

    for col in allColumns: # adds each col
        if col not in blacklist:
            validColumns.append(col)
    # note to self: dont put a print in here (crashes :/)
    texts = []
    ##print(f"columns {validColumns}")
    #f" title:\n{t}\n\n, ingredients:\n{i}\n\n, instructions:\n{ins}"
    ##print(len(examples))
    for rowIndex in range(0,len(examples[validColumns[0]])):

        entry = f""
        for col in validColumns: # for each col...:
                val = examples[col][rowIndex]
                entry += f"{col}: {examples[col][rowIndex]}\n"
            
        #print(f"entry: {entry}")
        texts.append(entry)

    tokenized = tokenizer( # words to numbers
        texts,
        padding="max_length",
        truncation=True,
        max_length=256 # reduced from 512 due to speed
    )
    # Add labels for causal language modeling
    tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
    return tokenized


train_size = 6000
test_size = int(train_size*0.1) # 10% of train

dataset = load_dataset("json", data_files=dataFile, split="train")
split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

if len(split_dataset["train"]) > train_size:
    split_dataset["train"] = split_dataset["train"].select(range(train_size))

if len(split_dataset["test"]) > test_size:
    split_dataset["test"] = split_dataset["test"].select(range(test_size))


tokenizer = AutoTokenizer.from_pretrained(modelName) # loads tokenizer

tokenizer.pad_token = tokenizer.eos_token 
tokenDataset = split_dataset.map(tokenizeFunc, batched=True,remove_columns=split_dataset["train"].column_names) # converts the dataset into the right format for the model (needs more space to do this)
print(f"token dataset: {tokenDataset}")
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
    max_memory={0: "14GiB", 1: "14GiB"} if torch.cuda.is_available() else None,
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
model = prepare_model_for_kbit_training(model) # prepares gradients
model = get_peft_model(model,LoraCon)
model.config.use_cache = False  # Disable cache for gradient checkpointing
model.print_trainable_parameters()
print("### LoRA Config Done ###")


trainingArgs = TrainingArguments(
    output_dir="./results/Recipes-2",
    #logging_dir="./logs", # training progress tracking
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_checkpointing=True,
    gradient_accumulation_steps=4,
    weight_decay=0.01,
    eval_strategy="steps",
    eval_steps=5000,
    save_strategy="epoch",
    logging_steps=500,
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