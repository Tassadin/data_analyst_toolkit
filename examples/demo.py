from analyst_toolkit import (
    load_data,
    validate_ranges,
    range_violations
)


df = load_data(
    "examples/consumer_shopping_behavior_survey.csv"
)

rules = {
    "Age": (0, 120)
}

print("\nVALIDATION SUMMARY\n")
print(
    validate_ranges(df, rules).to_string(index=False)
)

print("\nVALIDATION VIOLATIONS\n")
print(
    range_violations(df, rules).to_string(index=False)
)