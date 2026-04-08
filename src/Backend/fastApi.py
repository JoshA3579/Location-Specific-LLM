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
# CORS middleware

#app.mount("/static", StaticFiles(directory="src/Website/HTML"), name="static")

class UserQuery(pydantic.BaseModel): # structure of frontend query
    question: str
    history:list[dict] = []
    settings:dict={}



#@app.get("/")
#async def read_index():+
#    return FileResponse('src/Website/HTML/ChatPage.html')
# *** API ENDPOINTS BELOW ***
# ./results/checkpoint-200

@asynccontextmanager # runs when the server stops
async def lifespan(app: fastapi.FastAPI):
    modelPath = "./results/checkpoint-500"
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


@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery, request: Request): # isnt called directly
    tokenizer = request.app.state.tokenizer
    model = request.app.state.model
    systemPrompt = {"role":"system", 
                    "content":"you are a parameter extracting tool. you MUST Extract the 'location' and 'amenity' keys from the user query or as a BACKUP if its not mentioned in the user query,us the value provided in the SETTINGS section. "
                    "You should also add any other relevant keys you can identify such as 'budget', 'diet', 'transport', 'duration' or any other parameters you deem fit. "
                    "Respond ONLY! with a valid JSON object using double quotes, in this exact format, no other text: "
                    "{'location':'<location or null>, 'amenity':'<amenity or null'}"}
    #print(f"question = {data.question}")
    # 2. processing section / AI model logic!!!
    tool_feedback = None
    tool_response = BasicModel.askModel(data.question, data.history, data.settings, tool_feedback ,model, tokenizer, systemPrompt) # tool identification
    print(f"tool response: {tool_response}")
    try:
        jsonData = json.loads(tool_response)
        print("testing",flush=True)
            
        location = jsonData.get("location")
        amenity = jsonData.get("amenity")
        radius = 1000 # NEED TO CHANGE
        # rest of the points are usable via jsonData.get(...)
    except json.JSONDecodeError:
        print("json error", flush=True )
        location = None
        amenity = None
        radius = None
        
    systemPrompt={"role":"system",
                "content":"Your are a student financial assistant. Your job is to provide personal and practical recommendations for students based on their specific circumstances and location."
                "You will be give a set of parameters extracted from the user's query. You should use all provided parameters to tailor your response. You reccomendations are:"
                "Be specific to the given location (place, transport, prices), Be budget conscious & student friendly, account for any dietary, transport or personal prefereces, provide 2-4 options ranked by value for money, include approximate costs where possible."}
    if location != None or amenity != None: # locational tool needed 
        print("TOOL CALL", flush=True)
        #print(f"Logic:  requested {amenity} in {address}")

        overpassResults = BasicModel.overpassSearch(location, amenity, radius)
        tool_feedback = {"role":"tool","content": json.dumps(overpassResults)}

        # Updates history
        data.history.append({"role": "user", "content": data.question})
        #data.history.append({"role": "assistant", "content": ai_response})
        data.history.append({"role": "system", "content": "Tool feedback provided already"})
        
        systemPrompt = {"role": "system", "content": "Based on the SEARCH RESULTS provided & other knowledge, give a friendly answer to the user original question."}
        final_answer = BasicModel.askModel(data.question, data.history, data.settings, tool_feedback, model, tokenizer, systemPrompt)
        
        return {"answer": final_answer, "status": "success"}

    else: # no tool section
        print(f"NO TOOL", flush=True)
        final_answer = BasicModel.askModel(data.question, data.history, data.settings,tool_feedback, model, tokenizer, systemPrompt)
        return {"answer": final_answer, "status": "success"}



# to-do list:
# model utilizes past queries in the conversation (chat history) DONE
# settings page data saves temporarily and is used to modify AI responses.
# make settings data secure (not publically visible in frontend code)
# settings

# Command to load the API:
# #####uvicorn src."Backend".fastApi:app --reload jklhfhjk

# python -m uvicorn src.Backend.fastApi:app 
# --reload