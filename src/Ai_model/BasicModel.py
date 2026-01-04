from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
import nominatim # getting an address
from geopy.geocoders import Nominatim # OpenStreetMap API
import peft 
import os
import bitsandbytes
torch.cuda.empty_cache() # clears GPU memory
# deviceId = 0 if torch.cuda.is_available() else -1 # 0 for GPU & -1 for CPU
# meta-llama/Llama-3.2-3B-Instruct
geolocator = Nominatim(user_agent="my_financial_plan_app")
def get_location_context(city_name): # returns the full location details
    location = geolocator.geocode(city_name, addressdetails=True) # gets details
    
    if location:
        details = location.raw.get('address', {}) # extract address details
        return { # return format:
            "address": location.address,
            "country": details.get('country'),
            "state": details.get('state'),
            "latitude": location.latitude,
            "longitude": location.longitude
        }
    return None

def get_nearby_pois(lat, lon, radius=1000, searchVals=["grocery","convenience"]): # returns nearby points of interest
    #LIMITATION: need a way to pass the categories dynamically.
    #LIMITATION: radius is the same for all values
    api = overpy.Overpass()
    query = """"""
    for val in searchVals:
        query += f'node["{val}"](around:{radius},{lat},{lon});\n' # searches for v

    resuoneQuerylt = api.query(f"""
        {query}
    );
    out body;
    """)
    return result.nodes


def genericConvers(): 
    pipe = pipeline(task="text-generation", model="meta-llama/Llama-3.2-3B-Instruct", dtype="auto", device_map="auto")
    userInput = "yhh"
    while userInput != "exit":
        
        userInput = input("You: ")
        chat = [{"role": "user", "content": userInput}] # input
        response = pipe(chat, max_new_tokens=512) # output
        print(response[0]["generated_text"][-1]["content"])


def oneQuery(userInput : str):


    pipe = pipeline(task="text-generation", model="meta-llama/Llama-3.2-3B-Instruct", 
    dtype="auto", device_map="auto")

    chat = [{"role": "user", "content": userInput}] # input
    response = pipe(chat, max_new_tokens=512) # output
    return response[0]["generated_text"][-1]["content"]


def loadModel(modelPath: str, baseModel:str):
    print("Loading model...")
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(baseModel)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_type=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model
    baseModel = AutoModelForCausalLM.from_pretrained(
        baseModel,
        device_map="auto",
        quantization_config=quantization_config,
        offload_folder="/home/joshyeayea/Documents/Final_Year_Project/GIthub Clone Repo/AI-based-tool-for-location-specific-plans-for-financial-planning/src/Ai_model/offload", # folder to offload weights

    )
    model = peft.PeftModel.from_pretrained(baseModel, modelPath) # loads LoRA weights
    print("Model is ready")


def askModel(question: str, history: list[dict]):
    messages = [
        {"role": "system", "content": "You are a helpful financial advisor for UK students."}
    ]
    print("history ", history)
    if len(history) < 4:
        messages.extend(history) # all previous questions
    else:
        messages.extend(history[-4:]) # last 4 questions
    messages.append({"role": "user", "content": question})

    tokenized_chat = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to("cuda")
    
    outputs = model.generate(
        tokenized_chat, 
        max_new_tokens=250,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.2,
        temperature=0.7,
    )
    
    #with torch.no_grad(): # disables gradient calc for resources
        #outputs = model.generate(outputs, max_new_tokens=200, do_sample=True, temperature=0.7)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True) # decodes token
    if "assistant" in answer:
        answer =  answer.split("assistant")[1].strip() # cleans the response
        #answer = answer.split("user")[1].strip()


    return answer

tokenizer = None
model = None

