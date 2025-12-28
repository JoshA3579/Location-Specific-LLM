from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig
import transformers
from datasets import load_dataset
import torch
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb
import json
examples = {
    "Title": ["Dish Name"],
    "Cleaned_Ingredients": ["List of Ingredients"],
    "directions":["Step by Step Instructions"]
}

def tokenizeFunc(examples): # exampe parameter is just a placeholder for the actual dataset
    # needs to be variable based on the column values
    # note to self: dont put a print in here (crashes :/)
    tokenizer = AutoTokenizer.from_pretrained(modelName)
    tokenizer.pad_token = tokenizer.eos_token 
    columnKeys = []
    for key in examples.keys(): # returns every column val in the dataset
        if key != "Unnamed:0":
            columnKeys.append(key)


    texts = [
        f"### Title & Ingredients:\n{title}+{ingredients} +\n\n### Response:\n{directions}" # guess the instructions based on the title + ingredients?
        for title, ingredients, directions in zip(
            examples["title"],
            examples["ingredients"],
            examples["directions"],
        )
    ]
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=512

    )
print("tokenizer works")
modelName = "meta-llama/Llama-3.2-3B-Instruct"

# Load & tokenize the dataset
dataFiles = {
    "train": "src/Data/Training Data/recipe-ngl-llama2-train.json",
    "test": "src/Data/Training Data/recipe-ngl-llama2-test.json"
    }
dataset = load_dataset("json", data_files=dataFiles)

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
    quantization_config = nf4Config,
    device_map="auto" # assigns to GPU (if available)
)
tokenizer = AutoTokenizer.from_pretrained(modelName) # automatically detects the tokenizer class for the model
print("### Model Loaded ###")
#LoRA config:
LoraCon = LoraConfig(
    r=8,
    lora_alpha=16, # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj","v_proj"], # layers to be finetuned
)
model = get_peft_model(model,LoraCon)
model.print_trainable_parameters()
print("### LoRA Config Done")

# training arguments:
trainingArgs = TrainingArguments(
    output_dir="./results",
    logging_dir="./logs", # training progress tracking
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4, # Random number put down for now
    
    gradient_checkpointing=True, # saves memory on the backwards pass by recomputing activations instead of storing them, will take longer to process now !!!
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    num_train_epochs=3, # number of dataset passes
    fp16=True,  # Enable mixed precision training
    push_to_hub=False,
)

# Finetuning (via the trainer class):
trainer = Trainer(
    model=model,
    args=trainingArgs,
    train_dataset=tokenDataset["train"],
    eval_dataset=tokenDataset["test"],
)
print("### Right before trainer.train()! ###")
trainer.train()
print("### Trained!!!")