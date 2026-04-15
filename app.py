import streamlit as st
from rag_pipeline import create_db, search, generate_answer

st.title("Sahaayak - Smart Campus Assistant")

if "db" not in st.session_state:
    index, texts, model = create_db()
    st.session_state.index = index
    st.session_state.texts = texts
    st.session_state.model = model

query = st.text_input("Ask your question:")

if query:
    context = search(query, st.session_state.index, st.session_state.texts, st.session_state.model)
    answer = generate_answer(context, query)
    st.write(answer)