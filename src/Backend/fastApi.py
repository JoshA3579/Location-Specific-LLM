import fastapi # API framework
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
app = fastapi.FastAPI() # initialise API
app.add_middleware( # allows frontend to communicate with api (backend)
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    
)
#app.mount("/static", StaticFiles(directory="src/Website/HTML"), name="static")

class UserQuery(pydantic.BaseModel): # structure of frontend query
    question: str
    history:list[dict] = []





#@app.get("/")
#async def read_index():
#    # This sends your HTML file to the browser
#    return FileResponse('src/Website/HTML/ChatPage.html')
# *** API ENDPOINTS BELOW ***
modelPath = "./results/checkpoint-2000"
baseModelId = "meta-llama/Llama-3.2-3B-Instruct"

@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    # --- Startup: Runs when the server starts ---
    print(f"Starting up: Loading {baseModelId} with adapters from {modelPath}...")


    BasicModel.loadModel(modelPath, baseModelId)
    
    print("Model is ready for queries.")
    
    yield  # API halts
    
    # --- Shutdown: Runs when you stop the server (Ctrl+C) ---
    print("Shutting down: Cleaning up resources...")
    # import torch; torch.cuda.empty_cache()

@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery): # isnt called directly

    # 2. processing section / AI model logic!!!
    answer = BasicModel.askModel(data.question, data.history) # problem
    print("test")
    print(f"Question: {data.question}\nAnswer: {answer}\n")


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

# python -m uvicorn src.Backend.fastApi:app --reload