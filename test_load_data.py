import pandas as pd
import pytest

from load_data import REQUIRED_COLUMNS, clean_employee_data


def make_row(**overrides):
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 2,
        "overtime": "Yes",
        "travel_frequency": "Frequent",
        "years_at_company": 3,
        "attrition": "Yes",
    }
    row.update(overrides)
    return row


def test_missing_required_column_raises_clear_error():
    df = pd.DataFrame([make_row()]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_text_columns_are_trimmed_and_attrition_is_standardised():
    df = pd.DataFrame([make_row(department=" Sales ", attrition=" yes ")])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "attrition"] == "Yes"


def test_missing_values_get_documented_defaults():
    df = pd.DataFrame(
        [
            make_row(employee_id=1, monthly_income=4000),
            make_row(employee_id=2, monthly_income=6000),
            make_row(
                employee_id=3,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
        ]
    )
    cleaned = clean_employee_data(df).set_index("employee_id").loc[3]
    assert cleaned["department"] == "Unknown"
    assert cleaned["overtime"] == "No"
    assert cleaned["travel_frequency"] == "Rarely"
    assert cleaned["job_satisfaction"] == 3
    assert cleaned["monthly_income"] == 5000  # median of 4000 and 6000


def test_cleaning_does_not_modify_the_original_dataframe():
    df = pd.DataFrame([make_row(department=" Sales ")])
    clean_employee_data(df)
    assert df.loc[0, "department"] == " Sales "


def test_required_columns_match_the_csv_header():
    header = open("employees.csv").readline().strip().split(",")
    assert header == REQUIRED_COLUMNS
