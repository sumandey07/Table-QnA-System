# main.py
from fastapi import FastAPI
from app.models import QnARequest
from app.utils import load_data
from app.logic import (
    detect_role,
    extract_user_name,
    extract_department,
    extract_quarter,
    extract_year,
    detect_multiple_aggregations,
    is_department_lookup,
    answer_from_table,
    qa_pipeline,  # LLM pipeline for direct use in orchestrator
    get_people_in_department,
    generate_llm_answer,
)
import pandas as pd
import json  # For structured tool calls

app = FastAPI(title="CSV QnA with Agentic AI Orchestration")

# --- Define Tools and their properties for the LLM and Orchestrator ---

# This string is fed to the LLM to describe the tools
TOOL_DEFINITIONS_FOR_LLM = """
Here are the tools you can use. Select the best tool based on the user's question.
You must respond with a JSON object containing "tool_name" and "tool_args".
The "tool_args" should be a dictionary with "question" as a key, containing the original user question.

Example response:
{"tool_name": "tool_aggregation", "tool_args": {"question": "What are the total sales for the Marketing department?"}}

Tools:
1. tool_department_lookup(question: str): Finds which department a specific person belongs to. Use this if the user asks 'Where does [person's name] work?' or 'What department is [person's name] in?'. This tool needs access to the full dataset to find any person.
2. tool_people_in_department(question: str): Lists people in a given department. Use this if the user asks 'Who works in [department]?' or 'List employees in [department]'. This tool needs access to the full dataset to list all people.
3. tool_aggregation(question: str): Calculates sum, average, count, maximum, or minimum of sales figures based on specific departments, quarters, or years. Use this if the user asks for 'total sales', 'average sales', 'number of records', 'count', 'max sales', 'min sales'. This tool operates on data already filtered by the user's access level.
4. tool_general_qna(question: str): Provides a general answer from the available data. Use this if none of the specific tools above are suitable, or for broad questions about the data. This tool operates on data already filtered by the user's access level.
"""

# --- Tool Functions (these are called by the orchestrator) ---
TOOLS = {
    "tool_department_lookup": None,
    "tool_people_in_department": None,
    "tool_aggregation": None,
    "tool_general_qna": None,
}

TOOL_DF_CONTEXT = {
    "tool_department_lookup": "df_full",
    "tool_people_in_department": "df_full",
    "tool_aggregation": "df_filtered_by_access",
    "tool_general_qna": "df_filtered_by_access",
}


# Tool 1: Access Control and Initial Filtering (Mandatory first step, not LLM-selected)
def tool_access_control_and_filter(
    df: pd.DataFrame, question: str
) -> tuple[pd.DataFrame, str, str | None]:
    """
    Detects user role and applies initial data filtering based on access control.
    Returns filtered_df, detected_role, and an error message if access control fails.
    """
    role = detect_role(question)
    names = df["name"].unique().tolist()
    departments = df["department"].unique().tolist()

    filtered_df = df.copy()  # Start with a copy of the full dataframe
    error_message = None

    # Apply access control based on role
    if role == "Hr":
        dept = extract_department(question, departments)
        if not dept:
            error_message = "Could not identify HR department from question. Please specify a department."
            filtered_df = pd.DataFrame()  # Return empty df to signify no access
        else:
            filtered_df = df[df["department"].str.lower() == dept.lower()]
    elif role == "User":
        name = extract_user_name(question, names)
        if not name:
            error_message = (
                "Could not identify the user from question. Please specify a user name."
            )
            filtered_df = pd.DataFrame()  # Return empty df
        else:
            filtered_df = df[df["name"].str.lower() == name.lower()]

    if filtered_df.empty and not error_message:
        error_message = "No data available for your access level."

    return filtered_df, role, error_message


# Tool 2: Department Lookup for a Person (e.g., "Where does John work?")
def tool_department_lookup(
    question: str, df_full: pd.DataFrame, df_filtered_by_access: pd.DataFrame, role: str
) -> dict | None:
    """
    Handles queries asking about the department of a specific person.
    Uses the full DataFrame as `is_department_lookup` might reference names outside current access.
    """
    if df_full is None:
        return {
            "role_detected": role,
            "answer": "Internal error: Full data not provided for department lookup.",
        }

    names = df_full["name"].unique().tolist()  # Need all names for lookup
    # Although the LLM suggests this tool, we still verify the pattern for robustness
    if is_department_lookup(question, names):
        for name in names:
            if name.lower() in question.lower():
                rows = df_full[df_full["name"].str.lower() == name.lower()]
                if rows.empty:
                    return {
                        "role_detected": role,
                        "answer": f"No data found for {name}.",
                    }
                depts = rows["department"].unique().tolist()
                dept_str = ", ".join(depts)
                return {
                    "role_detected": role,
                    "filtered_rows": len(rows),
                    "answer": f"{name} is in the {dept_str} department.",
                    "source_rows": rows.head(100).to_dict(orient="records"),
                }
    # If LLM chose this tool but no name was found or pattern didn't fully match,
    # it implies the LLM made a less-than-perfect choice, so we can return a generic
    # "could not find" or let the orchestrator potentially fall back.
    # For now, we'll return a specific message.
    return {
        "role_detected": role,
        "answer": "Could not determine the person's department from the question.",
    }


# Tool 3: People in Department Lookup (e.g., "Who works in IT?")
def tool_people_in_department(
    question: str, df_full: pd.DataFrame, df_filtered_by_access: pd.DataFrame, role: str
) -> dict | None:
    """
    Handles queries asking for a list of people in a specific department.
    """
    if df_full is None:
        return {
            "role_detected": role,
            "answer": "Internal error: Full data not provided for people lookup.",
        }

    departments = df_full["department"].unique().tolist()
    dept = extract_department(question, departments)

    if dept:
        result = get_people_in_department(df_full, dept)  # This function is in logic.py
        if result:
            response = {
                "role_detected": role,
                "answer": result.get("answer", "Could not retrieve information."),
                "people": result.get("people", []),
                "source_rows": result.get("source_rows", []),
            }
            # Add filtered_rows if available (from source_rows length)
            if "source_rows" in result:
                response["filtered_rows"] = len(result["source_rows"])
            return response
    return {
        "role_detected": role,
        "answer": "Could not identify a department for the people lookup.",
    }


# Tool 4: Aggregation Queries (e.g., "Total sales for Q1 in Finance")
def tool_aggregation(
    question: str, df_full: pd.DataFrame, df_filtered_by_access: pd.DataFrame, role: str
) -> dict | None:
    """
    Handles aggregation queries (sum, average, count) on sales data.
    Operates on the already access-controlled df_filtered_by_access.
    """
    if df_filtered_by_access is None or df_filtered_by_access.empty:
        return {
            "role_detected": role,
            "answer": "No data available after access control for aggregation.",
        }

    aggs = detect_multiple_aggregations(question)
    if (
        not aggs and "total sales" in question.lower()
    ):  # Ensure 'total sales' is caught as a sum
        aggs.append("sum")

    if aggs:
        departments = (
            df_filtered_by_access["department"].unique().tolist()
        )  # Use filtered departments
        dept = extract_department(question, departments)
        quarter = extract_quarter(question)
        year = extract_year(question)

        # Further filter based on question specifics
        current_filtered_df = df_filtered_by_access.copy()
        if dept:
            current_filtered_df = current_filtered_df[
                current_filtered_df["department"].str.lower() == dept.lower()
            ]
        if quarter and "quarter" in current_filtered_df.columns:
            current_filtered_df = current_filtered_df[
                current_filtered_df["quarter"].str.upper() == quarter
            ]
        if year and "year" in current_filtered_df.columns:
            current_filtered_df = current_filtered_df[
                current_filtered_df["year"].astype(str) == year
            ]

        if current_filtered_df.empty:
            return {
                "role_detected": role,
                "answer": "No matching records after applying filters for aggregation.",
            }

        if "sales" not in current_filtered_df.columns:
            return {
                "role_detected": role,
                "answer": "Sales column not found in data for aggregation.",
            }

        result_dict = {}
        if "average" in aggs:
            result_dict["average"] = current_filtered_df["sales"].mean()
        if "sum" in aggs:
            result_dict["sum"] = current_filtered_df["sales"].sum()
        if "count" in aggs:
            result_dict["count"] = current_filtered_df.shape[0]
        if "max" in aggs:
            result_dict["max"] = current_filtered_df["sales"].max()
        if "min" in aggs:
            result_dict["min"] = current_filtered_df["sales"].min()

        llm_answer = generate_llm_answer(result_dict, question, dept)
        return {
            "role_detected": role,
            "filtered_rows": len(current_filtered_df),
            "answer": llm_answer,
            "source_rows": current_filtered_df.head(100).to_dict(orient="records"),
        }
    return {
        "role_detected": role,
        "answer": "Could not detect a valid aggregation type for sales.",
    }


# Tool 5: General Q&A (Fallback to LLM on filtered data)
def tool_general_qna(
    question: str, df_filtered_by_access: pd.DataFrame, role: str
) -> dict:
    """
    Fallback tool for general questions, uses LLM to answer from the filtered data.
    """
    if df_filtered_by_access is None or df_filtered_by_access.empty:
        return {
            "role_detected": role,
            "answer": "No data available after access control for general Q&A.",
        }

    answer = answer_from_table(df_filtered_by_access, question)
    return {
        "role_detected": role,
        "filtered_rows": len(df_filtered_by_access),
        "answer": answer,
        "source_rows": df_filtered_by_access.head(100).to_dict(orient="records"),
    }


# Populate the TOOLS dictionary with the actual function references
TOOLS["tool_department_lookup"] = tool_department_lookup
TOOLS["tool_people_in_department"] = tool_people_in_department
TOOLS["tool_aggregation"] = tool_aggregation
TOOLS["tool_general_qna"] = tool_general_qna


# --- Agentic Orchestrator ---


async def agentic_orchestrator(question: str, df_full: pd.DataFrame):
    """
    Orchestrates the process:
    1. Applies access control.
    2. Uses LLM to determine intent and call the appropriate tool.
    3. Returns the final answer.
    """
    # Step 1: Access Control and Initial Filtering (Always the first step)
    filtered_df_access_controlled, role, access_error = tool_access_control_and_filter(
        df_full, question
    )

    if access_error:
        return {"role_detected": role, "answer": access_error}
    if filtered_df_access_controlled.empty:
        # This case is usually covered by access_error, but as a safeguard
        return {
            "role_detected": role,
            "answer": "No data available after access control. Please refine your query or check your permissions.",
        }

    # Step 2: LLM-driven Tool Selection
    # Construct the prompt for the LLM to choose a tool
    tool_selection_prompt = f"""
{TOOL_DEFINITIONS_FOR_LLM}

User Question: "{question}"
Your JSON response:
"""
    try:
        # Call the LLM to get the chosen tool and its arguments
        llm_response_text = qa_pipeline(
            tool_selection_prompt, max_length=200, do_sample=False
        )[0]["generated_text"].strip()

        # Attempt to parse the LLM's response as JSON
        tool_call_info = json.loads(llm_response_text)

        tool_name = tool_call_info.get("tool_name")
        tool_args = tool_call_info.get("tool_args", {})

        if not tool_name or tool_name not in TOOLS:
            # LLM returned an invalid or unknown tool name, fall back to general Q&A
            print(
                f"LLM suggested invalid tool: {tool_name}. Falling back to general_qna."
            )
            tool_name = "tool_general_qna"
            tool_args = {"question": question}  # Ensure question is passed

        # Ensure the 'question' argument is present, as all our tools expect it
        if "question" not in tool_args:
            tool_args["question"] = question

        # Step 3: Dynamic Tool Execution
        selected_tool = TOOLS[tool_name]

        # Determine which DataFrame to pass based on the tool's context
        df_to_pass_name = TOOL_DF_CONTEXT.get(tool_name)
        if df_to_pass_name == "df_full":
            df_arg = df_full
        elif df_to_pass_name == "df_filtered_by_access":
            df_arg = filtered_df_access_controlled
        else:
            # Default or error case, should not happen if TOOL_DF_CONTEXT is well-defined
            df_arg = None

        # Call the selected tool function
        # All tools now accept df_full, df_filtered_by_access, and role
        final_response = selected_tool(
            question=tool_args["question"],
            # df_full=df_full Pass full df in case tool needs it (e.g., department lookup)
            df_filtered_by_access=df_arg,  # Pass filtered df
            role=role,
        )
        return final_response

    except json.JSONDecodeError as e:
        print(f"LLM response was not valid JSON: {llm_response_text}. Error: {e}")
        # Fallback to general Q&A if LLM doesn't return valid JSON
        return tool_general_qna(question, filtered_df_access_controlled, role)
    except Exception as e:
        print(f"Error during agent orchestration or tool execution: {e}")
        # Generic fallback for any other unexpected errors
        return {
            "role_detected": role,
            "answer": f"An internal error occurred while processing your request: {e}",
        }


# --- FastAPI Endpoint ---


@app.post("/query")
async def query_table(request: QnARequest):
    try:
        df = load_data()
    except RuntimeError as e:
        return {"error": str(e)}

    question = request.question
    return await agentic_orchestrator(question, df)
