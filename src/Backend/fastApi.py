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
    modelPath = "./results/checkpoint-2000"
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
    print("asking",flush=True)
    tokenizer = request.app.state.tokenizer
    model = request.app.state.model
    print(f"asking {BasicModel}",flush=True)
    # 2. processing section / AI model logic!!!
    answer = BasicModel.askModel(data.question, data.history, model, tokenizer) # problem
    print("bleleleleelel HJKLBGHKLBSsdDHBGFSDHBsfhj")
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