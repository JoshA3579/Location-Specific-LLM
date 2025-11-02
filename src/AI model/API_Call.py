
from google import genai

client = genai.Client(api_key="AIzaSyCn2eWgE3KbhP_AtrfFwhXGmnNDRxocsn8") 

response = client.models.generate_content(
    model="gemini-2.5-flash", contents="Explain why the sky is blue in a few words."
)
print(response.text)


"""
import google
import os

print(f"The 'google' module is being imported from: {google.__file__}")

# For good measure, print the directory it's in (if __file__ exists)
print(f"The containing directory is: {os.path.dirname(google.__file__)}")
"""