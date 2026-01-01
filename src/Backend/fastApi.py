import fastapi
import pydantic # data validation
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.Ai_model import BasicModel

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


#app.mount("/static", StaticFiles(directory="src/Website/HTML"), name="static")

#@app.get("/")
#async def read_index():
#    # This sends your HTML file to the browser
#    return FileResponse('src/Website/HTML/ChatPage.html')

@app.post("/ask") # endpoint for user queries
async def process_question(data: UserQuery):
    query = data.question
    # 2. processing section / AI model logic!!!
    answer = BasicModel.oneQuery(query)


    return{
        "answer": answer,
        "status": "success"
    }
# to-do list:
# model utilizes past queries in the conversation (chat history)
# settings page data saves temporarily and is used to modify AI responses.
# make settings data secure (not publically visible in frontend code)
# settings


# uvicorn src."Backend".fastApi:app --reload