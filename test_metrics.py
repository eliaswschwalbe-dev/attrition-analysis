import pandas as pd
import pytest

from metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample():
    """Six employees with hand-countable results.

    Sales: 3 people, 2 left (66.67%)    HR: 2 people, 0 left (0%)    IT: 1 person, 1 left (100%)
    Overtime Yes: 3 people, 3 left      Overtime No: 3 people, 0 left
    Satisfaction 1: 2 people, 2 left    Satisfaction 3: 4 people, 1 left (25%)
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT"],
            "monthly_income": [4000, 6000, 5000, 7000, 8000, 3000],
            "job_satisfaction": [1, 1, 3, 3, 3, 3],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes"],
            "attrition": ["Yes", "Yes", "No", "No", "No", "Yes"],
        }
    )


# --- attrition_rate -------------------------------------------------------

def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame({"employee_id": [1, 2, 3, 4], "attrition": ["Yes", "No", "No", "Yes"]})
    assert attrition_rate(df) == 50.0


def test_attrition_rate_rounds_to_two_decimals(sample):
    assert attrition_rate(sample) == 50.0
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_returns_zero_for_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


# --- attrition_by_department ---------------------------------------------

def test_attrition_by_department_returns_expected_columns(sample):
    result = attrition_by_department(sample)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_and_order(sample):
    result = attrition_by_department(sample)
    # Highest attrition first: IT 100, Sales 66.67, HR 0
    assert list(result["department"]) == ["IT", "Sales", "HR"]
    assert list(result["employees"]) == [1, 3, 2]
    assert list(result["leavers"]) == [1, 2, 0]
    assert list(result["attrition_rate"]) == [100.0, 66.67, 0.0]


# --- attrition_by_overtime -----------------------------------------------

def test_attrition_by_overtime_values(sample):
    result = attrition_by_overtime(sample).set_index("overtime")
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "employees"] == 3
    assert result.loc["No", "attrition_rate"] == 0.0


# --- average_income_by_attrition -----------------------------------------

def test_average_income_by_attrition_values(sample):
    result = average_income_by_attrition(sample).set_index("attrition")
    # Leavers: (4000 + 6000 + 3000) / 3 = 4333.33   Stayers: (5000 + 7000 + 8000) / 3 = 6666.67
    assert result.loc["Yes", "avg_monthly_income"] == 4333.33
    assert result.loc["No", "avg_monthly_income"] == 6666.67


# --- satisfaction_summary ------------------------------------------------

def test_satisfaction_rate_is_share_of_each_group_not_of_all_leavers():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "job_satisfaction": [1, 1, 2, 2, 2],
            "attrition": ["Yes", "No", "Yes", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 50.0
    assert result.loc[2, "attrition_rate"] == 66.67


def test_satisfaction_summary_counts_and_sort_order(sample):
    result = satisfaction_summary(sample)
    assert list(result["job_satisfaction"]) == [1, 3]
    assert list(result["total_employees"]) == [2, 4]
    assert list(result["leavers"]) == [2, 1]
    assert list(result["attrition_rate"]) == [100.0, 25.0]


def test_group_rates_never_exceed_100(sample):
    for func in (attrition_by_department, attrition_by_overtime, satisfaction_summary):
        assert (func(sample)["attrition_rate"] <= 100).all()
