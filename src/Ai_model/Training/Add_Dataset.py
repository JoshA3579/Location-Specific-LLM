from datasets import load_dataset
### loads & saves dataset to Data/Training Data from huggingface

def createDataSet(name): # loads and saves the datasets localy in JSON, from Huggingface
    
    ds = load_dataset(name)

    try:
        # loops through each section (train, test, etc...) if they exist
        for dsName, dsData in ds.items(): # .items() returns the name and the data
            objData = f"src/Data/Training Data/{name}-{dsName}.json"
            dsData.to_json(objData, index=False)
            print(f"Saved {dsName} split to {objData}")
            #index = false means the column names will not appear there
    except AttributeError:
        ds.to_json(f"src/Data/Training Data/{name.replace('/', '_')}.json")

createDataSet("Rif-SQL/time-series-uk-retail-supermarket-price-data") # change name for different huggingface
