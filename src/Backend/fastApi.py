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
    systemPrompt = ""
    #print(f"question = {data.question}")
    # 2. processing section / AI model logic!!!
    tool_response = BasicModel.askModel(data.question, data.history, model, tokenizer, systemPrompt)
    print(f"tool response: {tool_response}")
    if tool_response:
        print(f"Tool Response Section",flush=True)
        address = "Oxford"
        amenity = "Toilet"
        #print(f"Logic:  requested {amenity} in {address}")

        overpassResults = BasicModel.test_overpassSearch(address, amenity)
        tool_feedback = f"SEARCH RESULTS: {json.dumps(overpassResults)}"
        
        # Update history so the AI knows it already called the tool
        data.history.append({"role": "user", "content": data.question})
        #data.history.append({"role": "assistant", "content": ai_response})
        data.history.append({"role": "system", "content": tool_feedback})
        final_prompt = "Based on the SEARCH RESULTS provided, give a friendly answer to the user."
        data.history.append({"role": "system", "content": final_prompt})
        
        final_answer = BasicModel.askModel(final_prompt, data.history, model, tokenizer, systemPrompt)
        
        return {"answer": final_answer, "status": "success"}

    else:
        # No tool needed, just return the AI's normal chat response
        print(f"Default", flush=True)
        return {"answer": "blank", "status": "success"}

    answer = BasicModel.askModel(data.question, data.history, model, tokenizer) # problem
    print(f"answer: {answer}")
    #print(f"Question: {data.question}\nAnswer: {answer}\n",flush=True)


    return{
        "answer": {answer},
        "status": "success"
    }



# to-do list:
# model utilizes past queries in the conversation (chat history) DONE
# settings page data saves temporarily and is used to modify AI responses.
# make settings data secure (not publically visible in frontend code)
# settings

# Command to load the API:
# #####uvicorn src."Backend".fastApi:app --reload jklhfhjk

# python -m uvicorn src.Backend.fastApi:app 
# --reload