import fastapi # API framework
from fastapi import Request, FastAPI
import pydantic # data validation
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.Ai_model import BasicModel
#import nominatim # getting an address
import overpy # OpenStreetMap API
from contextlib import asynccontextmanager
import os
import json

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

class UserQuery(pydantic.BaseModel): # structure of frontend query
    question: str
    history:list[dict] = []
    settings:dict={}


@asynccontextmanager # runs when the server stops
async def lifespan(app: fastapi.FastAPI):
    modelPath = "./results/FoodCosts/outputs/checkpoint-500"
    baseModelId = "meta-llama/Llama-3.2-3B-Instruct"
    tokenizer, model = BasicModel.loadModel(modelPath, baseModelId)
    #print(f"basic model tokenizer: {tokenizer}, model: {model}", flush=True)
    app.state.tokenizer = tokenizer
    app.state.model = model
    print("Model is ready for queries.")
    
    yield  # API halts
    # --- Shutdown: Runs when you stop the server (Ctrl+C) ---
    print("Shutting down: Cleaning up resources...")
    del app.state.model
    # import torch; torch.cuda.empty_cache()
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Fixed: Use "*" to allow your frontend
    allow_credentials=True,
    allow_methods=["*"],      # Fixed: Allows POST and the pre-flight OPTIONS
    allow_headers=["*"],
)

app.mount("/docs", StaticFiles(directory="docs"), name="docs")
@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery, request: Request): # isnt called directly
    # Initialization:
    tokenizer = request.app.state.tokenizer
    model = request.app.state.model

    #Test Stage 0 (Prompt Extraction):
    """
    systempPrompt = {"role":"system",
        "content": "You are a parameter extraction tool. Extract the 'location' and  'amenity' keys from the user query. If none are provided Mark the keys as 'None'"
        "Respond ONLY with a valid JSON object using double quotes, no other text."
    }
    
    
    """


    jsonSettings = json.dumps(data.settings) # json format...
    # Stage 1:
    systemPrompt = {"role":"system", 
        "content":f"You are a parameter extraction tool. Extract the 'location' and 'amenity' keys from the user query. If either value is not explicitly mentioned in the query, use the value provided in the SETTINGS section as a fallback. "
        "Include any other relevant parameters you can identify, such as 'budget', 'diet', 'transport', or 'duration'. If a value cannot be determined from either the query or settings, set it to null. "
        "Respond ONLY with a valid JSON object using double quotes, no other text. "
        "Example output: {'location': 'Loughborough', 'amenity': 'restaurant', "
        "'budget': 'low', 'diet': null}\n\n"
        f"USER SETTINGS:\n{jsonSettings}"
    } # stage 1 system prompt:
    #print(f"question = {data.question}")
    #

    tool_feedback = None
    tool_response = BasicModel.askModel(data.question, data.history, data.settings, tool_feedback ,model, tokenizer, systemPrompt) # tool identification
    # Stage 2:
    print(f"tool response: {tool_response}")
    try:
        jsonData = json.loads(tool_response)
        print("testing",flush=True)
            
        location = jsonData.get("location")
        amenity = jsonData.get("amenity")
        radius = 1000

    except json.JSONDecodeError: # if error in formatting the json data, assume all are Null values
        print("json error", flush=True )
        location = None
        amenity = None
        radius = None
    # Stage 3:
    systemPrompt={"role":"system",
                "content":"You are a student financial assistant. Your job is to provide personalised, practical recommendations for student based on their specific cirumstances and location."
                    "You will be given a set of parameters extracted from the user's query alongside any relevant location data. Use ALL provided parameters to tailer your response."
                    "You will be given parameters from the users settings page, use these as a secondary option. Use any necessary parameters to tailer your response"
                    "Your recommendations must:\n"
                    "- Be specific to the given location, referencing real local "
                    "places, transport options, and prices where possible\n"
                    "- Be budget conscious and student friendly\n"
                    "- Account for any dietary, transport, or personal preferences\n"
                    "- Provide 2-4 options ranked by value for money\n"
                    "- Include approximate costs where possible\n"
                    "If location data is not provided, ask the user to clarify "
                    "their location before proceeding. "
                    "Respond in clear, friendly language appropriate for a student.\n\n"
                    f"USER SETTINGS:\n{jsonSettings}"
                } 
    #systemPrompt["content"] = systemPrompt["content"]+ "\n USER SETTINGS: \n"+ data.settings

    if location != None or amenity != None: # location and/or amenity provided:
        print("TOOL CALL", flush=True)
        #print(f"Logic:  requested {amenity} in {address}")

        overpassResults = BasicModel.overpassSearch(location, amenity, radius)
        tool_feedback = {"role":"tool","content": json.dumps(overpassResults)}

        # Updates history:
        #data.history.append({"role": "user", "content": data.question})
        #data.history.append({"role": "assistant", "content": ai_response})
        data.history.append({"role": "system", "content": "Tool feedback provided already"}) # indicates Location API has been called already
        
        #systemPrompt = {"role": "system", "content": "Based on the SEARCH RESULTS provided & other knowledge, give a friendly answer to the user original question."}
        final_answer = BasicModel.askModel(data.question, data.history, data.settings, tool_feedback, model, tokenizer, systemPrompt)
        
        return {"answer": final_answer, "status": "success"}

    else: # no tool section:
        print(f"NO TOOL", flush=True)
        final_answer = BasicModel.askModel(data.question, data.history, data.settings,tool_feedback, model, tokenizer, systemPrompt)
        return {"answer": final_answer, "status": "success"}

# Command to load the API:
# #####uvicorn src."Backend".fastApi:app --reload 

# python -m uvicorn src.Backend.fastApi:app 
# --reload