from analyst_toolkit import load_data, validate_schema

df = load_data(
    "examples/consumer_shopping_behavior_survey.csv"
)

schema = {
    "Response_ID": "integer",
    "Timestamp": "datetime",
    "Age": "integer",
    "Best_Shopping_Mode": "string",
    "Price_Comparison_Frequency": "numeric"
}

report = validate_schema(
    df,
    schema,
    strict=False
)

print("\nSCHEMA VALIDATION REPORT\n")
print(report.to_string(index=False))

print("\nSCHEMA VIOLATIONS\n")
print(report[~report["valid"]].to_string(index=False))