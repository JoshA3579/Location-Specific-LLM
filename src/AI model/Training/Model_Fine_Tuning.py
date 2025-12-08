from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
import torch
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb
import json

def tokenizeFunc(examples): # exampe parameter is just a placeholder for the actual dataset
    # needs to be variable based on the column values
    #return AutoTokenizer(examples["train"],padding="maxLength", truncation = True) 
    columnKeys = []
    for key in examples.keys(): # returns every column val in the dataset
        if key != "Unnamed:0":
            columnKeys.append(key)


    texts = [
        f"### Title & Ingredients:\n{title}+{ingredients} +\n\n### Response:\n{instructions}" # guess the instructions based on the title + ingredients?
        for title, ingredients, instructions in zip(
            examples["Title"],
            examples["Cleaned_Ingredients"],
            examples["Instructions"],
        )
    ]
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,

    )

modelName = "meta-llama/Llama-3.1-8B-Instruct"
# Load & tokenize the dataset
dataFiles = {
    "train": "src/Data/Training Data/recipe-ngl-llama2-train.json",
    "test": "src/Data/Training Data/recipe-ngl-llama2-test.json"
    }
dataset = load_dataset("json", data_files=dataFiles)

tokenDataset = dataset.map(tokenizeFunc, batched=True)
# Data innit

#Loading the model:
model = AutoModelForCausalLM.from_pretrained(
    modelName,
    load_in_4bit=True, # _bit quantization
    device_map="auto" # assigns to GPU (if available)
)
tokenizer = AutoTokenizer.from_pretrained(modelName) # automatically detects the tokenizer class for the model

#LoRA config:
LoraCon = LoraConfig(
    r=8,
    lora_alpha=16, # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj","v_proj"], # layers to be finetuned
)
model = get_peft_model(model,LoraCon)
model.print_trainable_parameters()

# training arguments:
trainingArgs = TrainingArguments(
    output_dir="./results",
    logging_dir="./logs", # training progress tracking
    per_device_train_batch_size=4,
    evaluation_strategy="epoch",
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
    train_dataset=tokenDataset,
)
trainer.train()