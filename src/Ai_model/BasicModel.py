from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
#import nominatim # getting an address
import overpy
from geopy.geocoders import Nominatim # OpenStreetMap API
import requests
from peft import PeftModel
import json
import re 
import gc
import time

### File containing Functions to load and use the model

torch.cuda.empty_cache() # clears GPU memory
# deviceId = 0 if torch.cuda.is_available() else -1 # 0 for GPU & -1 for CPU
# meta-llama/Llama-3.2-3B-Instruct
geolocator = Nominatim(user_agent="my_financial_plan_app")


def overpassSearch(address, amenity, distance): # API call, can make async in future
    print("Overpassing", flush=True)
    overpassUrl = "http://overpass-api.de/api/interpreter"
    
    coords = addr2Coords(address)
    if not coords:
        return {"error": f"Could not find coords for {address}"}
    
    lat = coords.latitude
    lon = coords.longitude

    #tags = {"shop":True}
    #shops = osmnx.features_from_point(
    #    (lat,long),
    #    tags=tags,
    #    dist = 1000 # km
    #)

    overpass_query = f"""
    [out:json][timeout:25];
    node["amenity"="{amenity}"]
        (around:{distance},{lat},{lon});
    out body;
    """
    try:
        decodedResponse = retryAPI(overpassUrl, overpass_query)
        return(decodedResponse)
    except requests.exceptions.JSONDecodeError:
        print("Failed to decode JSON. The response was:")
        print(decodedResponse.text) 
        return {"error": "Invalid JSON response"}

def retryAPI(URL ,query): # Created due to faulty wifi & 429 errors
    for i in range(3): # 3 attempts
        response =  response = requests.get(URL, params={'data': query}, timeout=30)
        if response.status_code ==200: # worked
            return response.json()
        elif response.status_code == 429: # server too busy
            print("Server is too busy")
            time.sleep(2)
    
    return None

    
def test_overpassSearch(address, amenity): # Testing purposes to Isolate error
    return[
        {"name": "The Pizza Place", "distance": "200m"},
        {"name": "Burger Joint", "distance": "500m"}
    ]

def addr2Coords(address): # gathers more info for the address, lat,long, full address, ...
    geolocator = Nominatim(user_agent="My_App") # creates the geolocator
    coords = geolocator.geocode(address) # returns the coords
    # coords contains place id, lat, long, display name, type, bounding box, address
    return coords


def genericConvers():  # basic converse using a pipeline
    pipe = pipeline(task="text-generation", model="meta-llama/Llama-3.2-3B-Instruct", dtype="auto", device_map="auto")
    userInput = "yhh"
    while userInput != "exit":
        
        userInput = input("You: ")
        chat = [{"role": "user", "content": userInput}] # input
        response = pipe(chat, max_new_tokens=512) # output
        print(response[0]["generated_text"][-1]["content"])


def loadModel(modelPath: str, baseModel: str):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    # temporary fix due to memory issues:
    tokenizer = AutoTokenizer.from_pretrained(baseModel)
    tokenizer.pad_token = tokenizer.eos_token # to prevent error: The attention mask is not set and cannot be inferred from input because pad token is same as eos token. As a consequence, you may observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results.
    #config = AutoConfig.from_pretrained(baseModel)
    #config.max_position_embeddings = 2048 # reduce cache reserves

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_type=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    #print(f"tokeizer: {tokenizer}", flush=True)
    prePeftModel = AutoModelForCausalLM.from_pretrained(
        baseModel,
        #config = config,
        device_map="auto",
        quantization_config=quantization_config,
        offload_folder="src/Ai_model/offload"
        #attn_implementation="flash_attention_2"
        )

    #model.eval()
    model = PeftModel.from_pretrained(prePeftModel, modelPath) # LoRA weights
    print("Model is ready", flush=True)
    return tokenizer, model





def askModel(user_query: str, history: list[dict], settings, tool_answers, model, tokenizer, systemPrompt): # where the question is asked from the api.

    messages = [
        systemPrompt,
        {"role":"system", "content": f"User profile and constraints:\n{json.dumps(settings,indent=2)}"},

    ]
    if tool_answers!=None:
        messages.append(tool_answers)
    print(f"message settings",flush=True)

    
    test_prompt = """
        You are a helpful assistant with access to the following tool:
        [overpassSearch(address='string', amenity='string')]
        Use this tool to find places like restaurants, hospitals, or parks in specific areas.

        RULES:
        1. If the user asks for a location-based search, your response MUST start with the tool call in brackets.
        2. Do not talk to the user until you have the search results.
        3. If no search is needed, just reply normally.
        """

    formattedHist = []

    print(len(history))
    print(history)
    for count in range(0,4):

        if len(history)>count:
            if history[count]["role"] == "system": # past responses
                formattedHist.append({"role": "assistant", "content": history['content']})
            else: # user responses
                formattedHist.append(history[count])
    
            
    
    messages.extend(formattedHist) # adds history 
    messages.append({"role": "user", "content": user_query}) # adds most-recent query


    #print(messages, flush=True)
    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=True, # text converted to token id instead of plain text
        add_generation_prompt=True, # tells model to respond
        return_tensors="pt" # pytorch tensor result
    ).to("cuda")
    print(f"before tokenized chat outputs: {messages}",flush=True)
    

    outputs = model.generate( # ERROR HERE, maybe tokenizer error?
        tokenized_chat,  # text
        max_new_tokens=200, # limits response
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1, # higher = less repetition
        do_sample=True, # required for temperature, if false will do "greedy search"
        top_p = 0.95,
        temperature=0.8, # "Randomness" of the model, higher is more random
    ) # model input, processing & output
    print("after :)")

    # Only decode newly generated tokens (exclude the prompt to avoid echoing history)
    generated_tokens = outputs[0][tokenized_chat.shape[-1]:] # most recent generation
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip() # converts to readable text

    return response

"""
    modelTools = [
        {
            "type":"function",
            "function":{
                "name":"overpassSearch",
                "description":"Gets relevant locational ameneties or places within a geographic area using OpenStreetMap data",
                "properties": {
                    "address":{
                        "type": "string",
                        "description": "The physical address or area to search (like 'London', 'berkshire')"
                    },
                    "amenity":{
                        "type": "string",
                        "description": "The type of amenity to look for (such as: 'restaurant', 'hospital')"
                    }
                },
                "required":["address", "amenity"]
            }
        }
    ]
"""
# python -m uvicorn src.Backend.fastApi:app --reload
