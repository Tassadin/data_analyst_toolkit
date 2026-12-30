from analyst_toolkit import load_data

df = load_data("examples/consumer_shopping_behavior_survey.csv")

print(df.head())
print(df.shape)
print(df.dtypes)