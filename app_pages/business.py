import streamlit as st

from src.learning_ui import show_result, ticket_form

st.set_page_config(layout="centered")
st.title("Customer Support Routing")
st.caption("Enter a customer message to find the support team that should handle it.")
if saved := ticket_form():
    show_result(saved[4])
