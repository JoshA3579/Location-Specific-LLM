import fastapi # API framework
import pydantic # data validation
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.Ai_model import BasicModel
import Nominatim # getting an address
import overpy # OpenStreetMap API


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

geolocator = Nominatim(user_agent="my_financial_plan_app")

def get_location_context(city_name): # returns the full location details
    location = geolocator.geocode(city_name, addressdetails=True) # gets details
    
    if location:
        details = location.raw.get('address', {}) # extract address details
        return { # return format:
            "address": location.address,
            "country": details.get('country'),
            "state": details.get('state'),
            "latitude": location.latitude,
            "longitude": location.longitude
        }
    return None

def get_nearby_pois(lat, lon, radius=1000, searchVals=["grocery","convenience"]): # returns nearby points of interest
    #LIMITATION: need a way to pass the categories dynamically.
    #LIMITATION: radius is the same for all values
    api = overpy.Overpass()
    query = """"""
    for val in searchVals:
        query += f'node["{val}"](around:{radius},{lat},{lon});\n' # searches for v

    result = api.query(f"""
        {query}
    );
    out body;
    """)
    return result.nodes

#app.mount("/static", StaticFiles(directory="src/Website/HTML"), name="static")

#@app.get("/")
#async def read_index():
#    # This sends your HTML file to the browser
#    return FileResponse('src/Website/HTML/ChatPage.html')
# *** API ENDPOINTS BELOW ***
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