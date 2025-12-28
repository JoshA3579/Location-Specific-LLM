from unsloth import FastLanguageModel
import torch

from trl import SFTTrainer
from transformers import TrainingArguments

maxLength = 2048
dtype = None
Load4B = True # 4 bit quantizization to reduce memory usage
directPath = "/var/snap/ollama/common/models/blobs/sha256-0addb1339a82385bcd973186cd80d18dcc71885d45eabd899781a118d03827d9"


# fintuning the model:
"""
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",], # remove some if memory issues
    lora_alpha=16, # scaling factor, recommended <= r or else overfitting
    lora_dropout=0, # recommended 0, can reduce overfitting if 1
    bias="none",
    use_gradient_checkpointing="unsloth", # true, false or unsloth
    random_state=3407, # number of deterministic runs
    use_rslora=False, # ???
    loftq_config= None, # enabling LoRA matrices ???
)

FastLanguageModel.for_inference(model)
"""