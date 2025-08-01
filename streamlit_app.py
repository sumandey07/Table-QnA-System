import streamlit as st
import requests
from login import login_page


def dashboard_page():
    API_URL = "http://localhost:8000/query"

    st.set_page_config(page_title="Dashboard - CSV QnA", layout="centered")

    st.title("CSV QnA with Role Based Access")

    st.success(f"Welcome, {st.session_state['username']}  ({st.session_state['role']})")

    st.markdown("Enter your question about the data:")

    question = st.text_area(
        "Your Question", placeholder="e.g., What are John Doe's sales figures?"
    )

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Contacting QnA system..."):
                try:
                    response = requests.post(API_URL, json={"question": question})
                    if response.status_code == 200:
                        result = response.json()
                        st.success("Answer retrieved!")

                        st.markdown(
                            f"** Role Detected:** `{result.get('role_detected', 'Unknown')}`"
                        )
                        st.markdown(
                            f"** Filtered Rows:** `{result.get('filtered_rows', 0)}`"
                        )
                        st.markdown("###  Answer:")
                        st.info(result.get("answer", "No answer."))

                        source_rows = result.get("source_rows", [])
                        if source_rows:
                            st.markdown("###  Sample of Filtered Data:")
                            st.dataframe(source_rows)
                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                except Exception as e:
                    st.error(f"Failed to reach FastAPI backend: {e}")

    if st.sidebar.button("Logout"):
        for key in ["logged_in", "username", "role"]:
            st.session_state.pop(key, None)
        st.rerun()


def main():
    if st.session_state.get("logged_in", False):
        dashboard_page()
    else:
        login_page()


if __name__ == "__main__":
    main()
