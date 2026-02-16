from bs4 import BeautifulSoup as Bs
import requests # Accessing HTTP on websites
import langchain
def returnResponse(urlString):
    try:
        response = requests.get(urlString)
        if response.status_code == 200:  # 200 means successful response
            soup = Bs(response.content, 'html.parser') # Actual Parsing
            texts = soup.stripped_strings # removes whitespaces
            full_text = ' '.join(texts) # joins all the text together
            return full_text
        else:
            print(f"Error: Received status code {response.status_code}")
            return None
    
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return None


def chunkText(full_textL, chunk_size = 512, overlap = 50): # sizes are temporary for now

    textSplit = langchain.RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = textSplit.split_text(full_textL)
    return chunks