import os
import spaces
import gradio as gr
from huggingface_hub import InferenceClient

MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"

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

client = InferenceClient(
    model=MODEL,
    token=os.getenv("HF_TOKEN")
)

@spaces.GPU
def generate_response(task, prompt):
    if not prompt.strip():
        return "Please enter a prompt or code."

    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": TASK_PROMPTS[task]},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content

    except Exception as exc:
        return f"Request failed: {exc}\n\nCheck HF_TOKEN secret in Space Settings."

with gr.Blocks(title="CodeLlama Code Assistant") as demo:
    gr.Markdown("# 🤖 CodeLlama Code Assistant")
    gr.Markdown("Local AI coding assistant powered by Ollama - Gradio version for Hugging Face")

    task = gr.Dropdown(
        label="Task type",
        choices=list(TASK_PROMPTS.keys()),
        value="Generate Code"
    )

    prompt = gr.Textbox(
        label="Code or prompt",
        lines=12,
        placeholder="Enter code to explain/debug/optimize, or describe code to generate..."
    )

    btn = gr.Button("Generate Response", variant="primary")

    output = gr.Markdown(label="CodeLlama Output")

    btn.click(
        fn=generate_response,
        inputs=[task, prompt],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()
