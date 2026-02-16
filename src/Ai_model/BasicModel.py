from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
import nominatim # getting an address
import overpy
from geopy.geocoders import Nominatim # OpenStreetMap API
import requests
import peft 

### File containing Functions to load and use the model

torch.cuda.empty_cache() # clears GPU memory
# deviceId = 0 if torch.cuda.is_available() else -1 # 0 for GPU & -1 for CPU
# meta-llama/Llama-3.2-3B-Instruct
geolocator = Nominatim(user_agent="my_financial_plan_app")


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



def overpassSearch(address, distance, amenity):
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


def addr2Coords(address):
    try:
        geolocator = Nominatim(user_agent="My_App") # creates the geolocator
        coords = geolocator.geocode(address) # returns the coords
        # coords contains place id, lat, long, display name, type, bounding box, address
        return coords
    
    except Exception as e:
        print("Error: "+e)
        return None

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


def loadModel(modelPath: str, baseModel:str): # loads the model with optimization and tokenizer loading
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


def askModel(question: str, history: list[dict]): # legacy version of loadModel that loads the model for each question (not ideal)
    messages = [
        {"role": "system", "content": "You are a helpful financial advisor. Format responses with clear line breaks and newlines between sections. With responses in a clear format for each section, separated by a blank line. For example:\nSection 1: [content]\n\nSection 2: [content]\n\nSection 3: [content]"}
    ]
    if len(history) < 4:
        messages.extend(history) # all previous questions
    else:
        messages.extend(history[-4:]) # last 4 questions
    messages.append({"role": "user", "content": question})

    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to("cuda")
    
    outputs = model.generate(
        tokenized_chat, 
        max_new_tokens=250,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.2,
        temperature=0.9, # "Randomness" of the model, higher is more random
    )

    # Only decode newly generated tokens (exclude the prompt to avoid echoing history)
    generated_tokens = outputs[0][tokenized_chat.shape[-1]:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    answer = answer.replace("However,", "\nHowever,")
    answer = answer.replace("Additionally,", "\nAdditionally,")
    return answer

tokenizer = None
model = None

