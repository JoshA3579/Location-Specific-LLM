import overpass
import requests
import json
import osmnx
from geopy.geocoders import Nominatim


def overpassSearch(lat,long):
    overpassUrl = "http://overpass-api.de/api/interpreter"

    tags = {"shop":True}
    shops = osmnx.features_from_point(
        (lat,long),
        tags=tags,
        dist = 1000 # km
    )

    overpass_query = '''
    [out:json];
    area[name="Zürich"][place="city"];
    node[amenity="toilets"](area);
    out;
    '''

    response = requests.get(overpassUrl, params={'data': overpass_query})
    decoded_data =json.loads(response.text)
    print("response: ")
    print(decoded_data)


def addr2Coords(address):
    geolocator = Nominatim(user_agent="My_App") # creates the geolocator
    coords = geolocator.geocode(address) # returns the coords
    print("works:")
    print(coords.latitude, coords.longitude)

addr2Coords("United Kingdom, Reading")