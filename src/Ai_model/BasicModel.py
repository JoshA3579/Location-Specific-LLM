from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
#import nominatim # getting an address
import overpy
from geopy.geocoders import Nominatim # OpenStreetMap API
import requests
import peft
import json
import re 
import gc
### File containing Functions to load and use the model

torch.cuda.empty_cache() # clears GPU memory
# deviceId = 0 if torch.cuda.is_available() else -1 # 0 for GPU & -1 for CPU
# meta-llama/Llama-3.2-3B-Instruct
geolocator = Nominatim(user_agent="my_financial_plan_app")

def decidingFunction(query): # needs to be in the format for llama models, function: name, description, parameters, ...
    tools = [
        {
            "type": "overpass_query",
            "function": {
                "name": "get_location-specific-data",
                "description": "Get N-specific ameneties, roads, buildings, etc. Use when the user asks about real places, nearby things, or map data.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The place name e.g 'Manchester', 'Warsaw' or the address",
                        },
                        "amenity": {
                            "type": "string",
                            "description": "What to search for e.g: 'Supermarket', 'pharmacy', 'corner shop'"
                        },
                            "additional-Info": {
                                "type": "string",
                                "description": "Any additional information needed for the search, this can be a range of criteria like: 'vegetarian', 'walking distance', 'cyclable', 'free-range'"
                            }
                        },
                        "required": ["location", "amenity", "additional-Info"]
                    }
                },
            },
    ]



def overpassSearch(address, distance, amenity): # API call, can make async in future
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
        response = requests.get(overpassUrl, params={'data': overpass_query})
        decoded_data = response.json()
        print("response: ")
        print(decoded_data)

        return(decoded_data)
    
    except Exception as e:
        print("Overpass resonse error!!!")
        return {"error":str(e)}


def addr2Coords(address): # gathers more info for the address, lat,long, full address, ...
    try:
        geolocator = Nominatim(user_agent="My_App") # creates the geolocator
        coords = geolocator.geocode(address) # returns the coords
        # coords contains place id, lat, long, display name, type, bounding box, address
        return coords
    
    except Exception as e:
        print("Error: "+e)
        return None

def genericConvers():  # basic converse using a pipeline
    pipe = pipeline(task="text-generation", model="meta-llama/Llama-3.2-3B-Instruct", dtype="auto", device_map="auto")
    userInput = "yhh"
    while userInput != "exit":
        
        userInput = input("You: ")
        chat = [{"role": "user", "content": userInput}] # input
        response = pipe(chat, max_new_tokens=512) # output
        print(response[0]["generated_text"][-1]["content"])


def oneQuery(userInput : str): # test call, legacy now due to being inefficient.


    pipe = pipeline(task="text-generation", model="meta-llama/Llama-3.2-3B-Instruct", 
    dtype="auto", device_map="auto") # sets the spec for the pipeline. 

    chat = [{"role": "user", "content": userInput}] # input
    response = pipe(chat, max_new_tokens=512) # output
    return response[0]["generated_text"][-1]["content"]


def loadModel(modelPath: str, baseModel:str): # loads the model with optimization and tokenizer loadin
    global model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    # temporary fix due to memory issues:
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
    print(f"tokeizer: {tokenizer}")
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")



    model.eval()
    print("Model is ready")




def askModel(user_query: str, history: list[dict]): # where the question is asked from the api.
    global model, tokenizer
    
    messages = [
        {"role": "system", "content": "You are a helpful financial advisor for UK students."}
    ]

    if len(history) < 4:# History
        messages.extend(history) # all previous questions
    else:
        messages.extend(history[-4:]) # last 4 questions
    messages.append({"role": "user", "content": user_query})
    print(f"tokeizer: {tokenizer}")
    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        #tools=tools, 
        tokenize=True, # text converted to token id instead of plain text
        add_generation_prompt=True, # tells model to respond
        return_tensors="pt" # pytorch tensor result
    ).to("cuda")
    print("ask model before tokenized chat outputs")
    

    outputs = model.generate( # ERROR HERE, maybe tokenizer error?
        tokenized_chat,  # text
        max_new_tokens=100, # limits response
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


tokenizer = None
model = None


# python -m uvicorn src.Backend.fastApi:app --reload
