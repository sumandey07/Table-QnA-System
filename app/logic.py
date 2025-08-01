# logic.py
from datetime import datetime
from transformers import pipeline
import re
import pandas as pd # Added for type hinting in get_people_in_department
from typing import Optional # Added for Optional type hint

# Initialize the LLM pipeline globally
# This will download the model the first time it's run
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-large", tokenizer="google/flan-t5-large")

# Role Detection
def detect_role(question: str):
    prompt = f"""Determine the user role from the question. Possible roles: Admin, HR, User.\nQuestion: {question}\nRole:"""
    response = qa_pipeline(prompt, max_length=10, do_sample=False)
    role = response[0]["generated_text"].strip().lower().capitalize()
    return role if role in ["Admin", "Hr", "User"] else "User"

def extract_year(question: str):
    if "this year" in question.lower():
        return str(datetime.now().year)
    match = re.search(r"\b(20\d{2})\b", question)
    return match.group(1) if match else None
# User name from question
def extract_user_name(question: str, names: list):
    name_list = ", ".join(names)
    prompt = f"""From the question below, extract the person name. Valid names: {name_list}\nQuestion: {question}\nName:"""
    response = qa_pipeline(prompt, max_length=20, do_sample=False)
    name = response[0]["generated_text"].strip().title()
    return name if name in names else None

# Department extractor (uses regex first, then LLM)
def extract_department(question: str, departments: list) -> str:
    """
    Tries to extract department using regex first, then falls back to LLM (FLAN-T5).
    """
    # Try regex match first
    for dept in departments:
        if re.search(rf"\b{re.escape(dept)}\b", question, re.IGNORECASE):
            return dept

    # Fall back to LLM
    dept_list = ", ".join(departments)
    prompt = f"""Identify the department related to the question. Valid departments: {dept_list}\nQuestion: {question}\nDepartment:"""
    response = qa_pipeline(prompt, max_length=20, do_sample=False)
    dept = response[0]["generated_text"].strip().title()

    return dept if dept in departments else None

# Quarter extractor
def extract_quarter(question: str):
    match = re.search(r"\bQ([1-4])\b", question, re.IGNORECASE)
    if match:
        return f"Q{match.group(1)}"
    elif "last quarter" in question.lower():
        current_quarter = (datetime.now().month - 1) // 3 + 1
        last_q = 4 if current_quarter == 1 else current_quarter - 1
        return f"Q{last_q}"
    elif "this quarter" in question.lower():
        current_quarter = (datetime.now().month - 1) // 3 + 1
        return f"Q{current_quarter}"
    return None

# Aggregation detection (multiple types)
def detect_multiple_aggregations(question: str) -> list:
    """
    Detects one or more aggregation types (sum, average, count) from the question.
    """
    aggregations = []
    q_lower = question.lower()

    if re.search(r"average|mean|avg", q_lower):
        aggregations.append("average")
    if re.search(r"total|sum", q_lower):
        aggregations.append("sum")
    if re.search(r"how many|number of|count", q_lower):
        aggregations.append("count")
    if re.search(r"maximum|max|highest", q_lower):
        aggregations.append("max")
    if re.search(r"minimum|min|lowest", q_lower):
        aggregations.append("min")

    return aggregations

# Default LLM-based QnA
def answer_from_table(filtered_df: pd.DataFrame, question: str, max_rows: int = 20):
    table_str = filtered_df.head(max_rows).to_csv(index=False)
    prompt = f"""You are a helpful assistant. Use only the following data to answer the question:\n{table_str}\n\nQuestion: {question}\nAnswer:"""
    result = qa_pipeline(prompt, max_length=100, do_sample=False)
    return result[0]["generated_text"].strip()

def is_department_lookup(question: str, names: list) -> bool:
    """
    Detect questions asking about the department of a given person.
    Handles variations like:
    - "Michael is in which department?"
    - "In which department does Ursula work?"
    - "What department is Sarah from?"
    """
    name_pattern = "|".join(re.escape(name.lower()) for name in names)
    patterns = [
        rf"\b({name_pattern})\b.*\bdepartment\b",
        rf"\bdepartment\b.*\b({name_pattern})\b",
        rf"\bin which department does\b.*\b({name_pattern})\b",
        rf"\bwhat department is\b.*\b({name_pattern})\b",
        rf"\b({name_pattern})\b.*\bwork(s)?\b.*\bdepartment\b"
    ]
    question_lower = question.lower()
    return any(re.search(p, question_lower) for p in patterns)

def get_people_in_department(df: pd.DataFrame, department: str) -> dict:
    if "department" not in df.columns or "name" not in df.columns:
        return {"answer": "Required columns not found in data."}

    # Normalize department string
    filtered_df = df[df["department"].str.strip().str.lower() == department.strip().lower()]

    if filtered_df.empty:
        return {"answer": f"No people found in {department} department."}

    unique_people = filtered_df.drop_duplicates(subset=["name"])

    return {
        "answer": f"{len(unique_people)} people found in {department} department.",
        "people": unique_people[["name", "department"]].to_dict(orient="records"),
        "source_rows": filtered_df.head(100).to_dict(orient="records")
    }

def generate_llm_answer(metrics: dict, question: str, department: Optional[str] = None) -> str:
    """
    Generates a natural language answer based on computed metrics (average, sum, count, max, min)
    and the original question, using an LLM.
    """
    metric_parts = []
    if "average" in metrics:
        metric_parts.append(f"average sales is ${metrics['average']:.2f}")
    if "sum" in metrics:
        metric_parts.append(f"total sales is ${metrics['sum']:.2f}")
    if "count" in metrics:
        metric_parts.append(f"{int(metrics['count'])} records found")
    if "max" in metrics:
        metric_parts.append(f"maximum sales is ${metrics['max']:.2f}")
    if "min" in metrics:
        metric_parts.append(f"minimum sales is ${metrics['min']:.2f}")

    metric_info = "; ".join(metric_parts) # This line correctly joins the metric parts
    
    prompt = f"""
You are a helpful assistant. The user asked: \"{question}\"
We have computed the following for the {department or 'filtered'} data:
{metric_info}

Provide a friendly and informative answer based on these values.
Answer:
""" # The f-string is correctly closed here

    response = qa_pipeline(prompt, max_length=100, do_sample=False) # The qa_pipeline call is on its own line
    return response[0]["generated_text"].strip() # The return statement is present and correct