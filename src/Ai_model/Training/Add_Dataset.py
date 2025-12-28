from datasets import load_dataset

def createDataSet(name): # loads and saves the datasets localy in JSON, from Huggingface
    ds = load_dataset(name) # change name for the dataset


    # loops through each section (train, test, etc...)
    for dsName, dsData in ds.items(): # .items() returns the name and the data
        objData = f"src/Data/Training Data/{name}-{dsName}.json"
        dsData.to_json(objData, index=False)
        print(f"Saved {dsName} split to {objData}")
        #index = false means the column names will not appear there

createDataSet("Hieu-Pham/kaggle_food_recipes")
