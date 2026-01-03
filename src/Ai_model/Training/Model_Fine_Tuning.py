import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # dynamic memory allocation for cuda on the GPU, need to research!!!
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
    tokenized = tokenizer( # words to numbers
        texts,
        padding="max_length",
        truncation=True,
        max_length=512
    )
    # Add labels for causal language modeling
    tokenized["labels"] = tokenized["input_ids"].copy() # labels are the same as input ids in this case, causes an error otherwise
    return tokenized
print("tokenizer works")
modelName = "meta-llama/Llama-3.2-3B-Instruct"

# Load & tokenize the dataset
dataFiles = {
    "train": "src/Data/Training Data/recipe-ngl-llama2-train.json",
    "test": "src/Data/Training Data/recipe-ngl-llama2-test.json"
    }
dataset = load_dataset("json", data_files=dataFiles)


dataset["train"] = dataset["train"].select(range(min(10000, len(dataset["train"])))) # training size!!, 10k for testing purposes
dataset["test"] = dataset["test"].select(range(min(2000, len(dataset["test"]))))

tokenDataset = dataset.map(tokenizeFunc, batched=True) # converts the dataset into the right format for the model (needs more space to do this)
print("### Dataset Loaded ###")
# Data innit
nf4Config = BitsAndBytesConfig( # 4-bit Quantization:
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
#model_double_quant = AutoModelForCausalLM.froUserWarning: None of the inputs have requires_grad=True. Gradients will be Nonem_pretrained(model_id, quantization_config=double_quant_config) # 2nd quantization, saving around 0.4bits per parameter (use if running into more memory issues)
#Loading the model:
model = AutoModelForCausalLM.from_pretrained(
    modelName,
    quantization_config = nf4Config,
    device_map="auto" # assigns to GPU (if available)
)
tokenizer = AutoTokenizer.from_pretrained(modelName) # automatically detects the tokenizer class for the model
print("### Model Loaded ###")
#LoRA config:
LoraCon = LoraConfig( # Low-Rank Adaptation, training only a small number of parameters
    r=8,
    lora_alpha=16, # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj","v_proj"], # layers to be finetuned
)

torch.cuda.empty_cache()
model.enable_input_require_grads()
model = get_peft_model(model,LoraCon)
model.config.use_cache = False  # Disable cache for gradient checkpointing, generate a minior incompatability error if true, also only useful with inferencing
model.print_trainable_parameters()
print("### LoRA Config Done")

# training arguments:
trainingArgs = TrainingArguments(

    output_dir="./results",
    logging_dir="./logs", # training progress tracking
    per_device_train_batch_size=2,
    per_device_eval_batch_size=4, # Random number put down for nowf
    gradient_checkpointing=True, # saves memory on the backwards pass by recomputing activations instead of storing them, will take longer to process now !!!
    weight_decay=0.01,
    eval_strategy="epoch", #
    save_steps=500,
    save_strategy="steps", # saves periodically
    logging_steps=10,
    num_train_epochs=3, # number of dataset passes
    fp16=True,  # Enable mixed precision training
    push_to_hub=False,
    max_seq_length=512, # limits sequence size
    max_steps=20000, # training limit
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