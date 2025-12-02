import pandas as pd

data = pd.read_json("AutoSDT_5k_with_license.json")

print(data.columns)

input_instructions = data["instruction"].tolist()

print(input_instructions[:1])  # Print the first 5 input instructions for verification