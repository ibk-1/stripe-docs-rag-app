import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/query"

st.set_page_config(page_title="Stripe RAG Assistant", layout="wide")

st.title("💳 Stripe Documentation Assistant")
st.markdown("Ask anything about Stripe docs!")
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []

# ------------------------
# Session State (chat history)
# ------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------
# Display chat history
# ------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------
# User Input
# ------------------------
if prompt := st.chat_input("Ask a question about Stripe..."):

    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = requests.post(API_URL, json={"query": prompt})

            if response.status_code == 200:
                data = response.json()

                answer = data["answer"]
                sources = data["sources"]
                latency = data["latency"]

                st.markdown(answer)

                # Show latency
                st.caption(f"⏱️ Response time: {latency:.2f}s")

                # Show sources
                with st.expander("📚 Sources"):
                    for i, src in enumerate(sources):
                        st.markdown(f"**Source {i+1}:**")
                        st.write(src["text"])
                        st.divider()

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            else:
                st.error("Error connecting to API")