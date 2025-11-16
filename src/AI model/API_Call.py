
from google import genai

client = genai.Client(api_key="AIzaSyCn2eWgE3KbhP_AtrfFwhXGmnNDRxocsn8") 

#response = client.models.generate_content(
#    model="gemini-2.5-flash", contents="What are some cheap meals in the UK using pasta?"
#)
#print(response.text)

def generate_answer(query) -> str:
    client = genai.Client(api_key="AIzaSyCn2eWgE3KbhP_AtrfFwhXGmnNDRxocsn8") 
    prompt = "generate an answer based on the following format:" \
    "Question:"+ query+"\n " \
    "" \
    "References: <list of references> \n " 

    response = client.models.generate_content(
        model="gemini-2.5-flash", contents=prompt)

    return response.text


print(generate_answer("can i do fine-chuning on gemini-2.5-flash?"))



