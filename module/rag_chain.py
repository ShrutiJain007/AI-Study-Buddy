import streamlit as st
from langchain_ollama import ChatOllama


@st.cache_resource(show_spinner = False)
def get_llm():

    llm = ChatOllama(
        model="phi3"
    )

    return llm