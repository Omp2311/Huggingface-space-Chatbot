import ollama
import streamlit as st


MODEL = "OmCodellama:latest"

TASK_PROMPTS = {
    "Generate Code": (
        "You are a senior software engineer. Generate clear, correct, production-quality "
        "Python code for the user's request. Include only the code inside a Python code block "
        "when no explanation is requested."
    ),
    "Explain Code": (
        "You are a patient programming instructor. Explain the supplied code clearly and "
        "accurately. Include a high-level summary, step-by-step explanation, and important "
        "edge cases."
    ),
    "Debug Code": (
        "You are an expert debugging assistant. Identify defects, explain their causes, "
        "provide a corrected implementation, and list the behavior changes. Do not repeat "
        "the original code unchanged."
    ),
    "Optimize Code": (
        "You are a performance engineer. Analyze time and space complexity, identify "
        "bottlenecks, provide an optimized implementation, and explain trade-offs."
    ),
}


st.set_page_config(page_title="CodeLlama Code Assistant", page_icon="🤖", layout="wide")

st.title("CodeLlama Code Assistant")
st.caption("Local AI coding assistant powered by Ollama")

task = st.selectbox("Task type", list(TASK_PROMPTS))
prompt = st.text_area(
    "Code or prompt",
    height=260,
    placeholder="Enter code to explain/debug/optimize, or describe code to generate...",
)

if st.button("Generate Response", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Please enter a prompt or code.")
    else:
        try:
            with st.spinner("CodeLlama is generating a response..."):
                response = ollama.chat(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": TASK_PROMPTS[task]},
                        {"role": "user", "content": prompt},
                    ],
                )

            st.subheader("CodeLlama Output")
            st.markdown(response["message"]["content"])
        except Exception as exc:
            st.error(f"Ollama request failed: {exc}")
            st.info(f"Verify that Ollama is running and the model is available: ollama pull {MODEL}")
