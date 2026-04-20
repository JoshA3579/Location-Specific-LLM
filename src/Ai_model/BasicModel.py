from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
import overpy
from geopy.geocoders import Nominatim # OpenStreetMap API
import requests
from peft import PeftModel
import json
import gc
import time

### File containing API calls, Model loading & querying  functions.

torch.cuda.empty_cache() # clears GPU memory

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

    # Overpass Structure:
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
        responses = decodedResponse.get("elements",[])
        if not responses:
            return {"status": "no_results", "data":[]}
        
        filteredResults = []
        for val in responses:
            tag = val.get("tags",{})


        return(decodedResponse)
    except requests.exceptions.JSONDecodeError:
        print("Failed to decode JSON. The response was:")
        print(decodedResponse.text) 
        return {"error": "Invalid JSON response"}

def retryAPI(URL ,query): #= unreliable wifi & 429 errors:
    for i in range(3): # 3 attempts
        response =  response = requests.get(URL, params={'data': query}, timeout=6) # wait time needs to be < specifed in report
        if response.status_code ==200: # successful response.
            return response.json()
        elif response.status_code == 429: # server too busy, wait 1 second
            print("Server is too busy")
            time.sleep(1)
    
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



def loadModel(modelPath: str, baseModel: str): # Loads the model, called by the API 
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    tokenizer = AutoTokenizer.from_pretrained(baseModel)
    tokenizer.pad_token = tokenizer.eos_token
    #config = AutoConfig.from_pretrained(baseModel)
    #config.max_position_embeddings = 2048 # reduce cache reserves

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        #bnb_4bit_compute_type=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    #print(f"tokeizer: {tokenizer}", flush=True)
    prePeftModel = AutoModelForCausalLM.from_pretrained( # uses PEFT compression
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
    ]
    if tool_answers!=None: # Not empty
        messages.append(tool_answers)
    print(f"message settings",flush=True)

    formattedHist = []

    print(len(history))
    print(history)
    for count in range(0,4):

        if len(history)>count:
            if history[count]["role"] == "system": # past responses
                formattedHist.append({"role": "assistant", "content": history[count]["content"]}) # changes role value from system to assistant to avoid confusion
            else: # user responses
                formattedHist.append(history[count])
    
            
    
    messages.extend(formattedHist) # adds history 
    #messages.append({"role": "user", "content": user_query}) # adds query


    #print(messages, flush=True)
    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=True, # text to token id ...
        add_generation_prompt=True, # tells model to respond
        return_tensors="pt" # pytorch tensor result
    ).to("cuda")
    print(f"before tokenized chat outputs: {json.dumps(messages,indent=2)}",flush=True)
    

    outputs = model.generate(
        tokenized_chat, 
        max_new_tokens=300, # limits response size
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1, # higher = less repetition
        temperature=0.8, # "Randomness" of the model, higher is more random
        do_sample=True, # required for temperature, if false will do "greedy search"
        top_p = 0.95,
    ) # model input, processing & output
    print("after :)")

    # Only decode newly generated tokens (exclude the prompt to avoid echoing history)
    generated_tokens = outputs[0][tokenized_chat.shape[-1]:] # most recent generation
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip() # converts to readable text

    return response

print(json.dumps(addr2Coords("Loughborough").raw, indent=4))

# Command to Load the API & the model
# python -m uvicorn src.Backend.fastApi:app --reload
