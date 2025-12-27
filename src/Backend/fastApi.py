import fastapi
import pydantic # data validation
from fastapi.middleware.cors import CORSMiddleware
app = fastapi.FastAPI() # initialise API
app.add_middleware( # allows frontend to communicate with api (backend)
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserQuery(pydantic.BaseModel): # structure of frontend query
    question: str

@app.get("/") # test endpoint    

def home():
    return {"status":"API is running!"}

@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery):
    query = data.question
    ai_answer = "Ai received: "+query i'\gh + " LOGIC GOES HERE!" # placeholder
    # 2. processing section / AI model logic!!!

    return{
        "answer": ai_answer,
        "status": "success"
    }

# uvicorn src."Backend".fastApi:app --reload