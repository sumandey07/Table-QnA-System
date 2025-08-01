import streamlit as st
import pandas as pd
import hashlib
import os

USER_DB = "user_credentials.csv"

# def hash_password(password):
#     return hashlib.sha256(password.encode()).hexdigest()


def load_user_db():
    if not os.path.exists(USER_DB):
        return pd.DataFrame(columns=["username", "password", "role", "user_id"])
    return pd.read_csv(USER_DB)


def check_user_exists(username, user_db):
    return username in user_db["username"].values


def validate_login(username, password, user_db):
    # hashed = hash_password(password)
    user = user_db[
        (user_db["username"] == username) & (user_db["password"] == password)
    ]
    if not user.empty:
        return user.iloc[0]["role"]
    return None


def login_page():

    st.set_page_config(page_title="Login - CSV QnA", layout="centered")
    st.title("CSV QnA with Role-Based Access")

    st.subheader("Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        user_db = load_user_db()
        role = validate_login(username, password, user_db)
        if role:
            st.session_state["logged_in"] = True
            st.session_state["username"] = username
            st.session_state["role"] = role
            st.rerun()
        else:
            st.error("Invalid username or password")
