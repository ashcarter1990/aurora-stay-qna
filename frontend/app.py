
import streamlit as st
import requests

# Configuration
BACKEND_URL = "http://localhost:7860"

# Page configuration
st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)

# Sidebar parameters
with st.sidebar:
    st.header("⚙️ Parameters")

    k = st.slider(
        "Chunks to retrieve (k)",
        min_value=1,
        max_value=10,
        value=2
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

    top_p = st.slider(
        "Top P",
        min_value=0.1,
        max_value=1.0,
        value=1.0,
        step=0.1
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64
    )

# Main interface
st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies.")

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the cancellation policy?"
)

# Submit request
if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        endpoint = (
            "/v1/answer"
            if response_type == "Answer only"
            else "/v1/answer_with_relevant_chunks"
        )

        payload = {
            "query": query.strip(),
            "k": k,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Generating your answer..."):

                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=180
                )

            if response.ok:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type == "Answer + Relevant Chunks":
                    st.subheader("Relevant Chunks")

                    for i, chunk in enumerate(
                        result["relevant_chunks"], start=1
                    ):
                        with st.expander(f"Chunk {i}"):
                            st.write(chunk)

            else:
                st.error(
                    f"API Error ({response.status_code}): "
                    f"{response.text}"
                )

        except requests.exceptions.Timeout:
            st.error("The request timed out. Please try again.")

        except requests.exceptions.RequestException as e:
            st.error(f"Unable to connect to the backend: {e}")

        except (ValueError, KeyError) as e:
            st.error(f"Unexpected API response: {e}")
