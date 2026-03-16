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
origins = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:5000",  
    "http://localhost:5000",
]
app.add_middleware( # allows frontend to communicate with api (backend)
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class UserQuery(pydantic.BaseModel): # structure of frontend query
    question: str
    history:list[dict] = []




#app.mount("/static", StaticFiles(directory="src/Website/HTML"), name="static")

#@app.get("/")
#async def read_index():
#    # This sends your HTML file to the browser
#    return FileResponse('src/Website/HTML/ChatPage.html')
# *** API ENDPOINTS BELOW ***
modelPath = "results/checkpoint-500"
baseModelId = "meta-llama/Llama-3.2-3B-Instruct"

@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    # --- Startup: Runs when the server starts ---
    print(f"Starting up: Loading {baseModelId} with adapters from {modelPath}...")

    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True" #dynamic memory allocation (GPU is at limit)
    
    # Assuming BasicModel is your helper class/module
    # We load it here once so it stays in VRAM
    BasicModel.loadModel(modelPath, baseModelId)
    
    print("Model is ready for queries.")
    
    yield  # The API stays here while it's running
    
    # --- Shutdown: Runs when you stop the server (Ctrl+C) ---
    print("Shutting down: Cleaning up resources...")
    # Optional: If you want to clear GPU memory specifically
    # import torch; torch.cuda.empty_cache()

# 4. Initialize FastAPI with Lifespan and CORS
app = fastapi.FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.post("/ask") # endpoint for user queries@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery): # isnt called directly
    try:
        # 2. processing section / AI model logic!!!
        answer = BasicModel.askModel(data.question, data.history)


        return{
            "answer": answer,
            "status": "success"
        }
    except Exception as e:
        print("Error processing question:", e)
        return {
            "answer": "Sorry, there was an error processing your question.",
            "status": "error"
        }


# to-do list:
# model utilizes past queries in the conversation (chat history) DONE
# settings page data saves temporarily and is used to modify AI responses.
# make settings data secure (not publically visible in frontend code)
# settings

# Command to load the API:
# #####uvicorn src."Backend".fastApi:app --reload jklhfhjk

# python -m uvicorn src.Backend.fastApi:app --reload