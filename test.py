import pandas as pd

data = pd.read_json("AutoSDT_5k.json")

print(data.columns)

input_instructions = data["output"].tolist()

print(input_instructions[:1])  # Print the first 5 input instructions for verification