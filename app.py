import spaces
import gradio as gr
import torch
from transformers import pipeline

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

TASK_PROMPTS = {
    "Generate Code": "You are a senior software engineer. Generate clear, correct Python code. Give code in a code block.",
    "Explain Code": "You are a patient programming instructor. Explain the code step by step with edge cases.",
    "Debug Code": "You are an expert debugging assistant. Find the bug, explain cause, give corrected code.",
    "Optimize Code": "You are a performance engineer. Give time/space complexity and optimized code.",
}

pipe = pipeline(
    "text-generation",
    model=MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)

@spaces.GPU
def generate_response(task, prompt):
    if not prompt.strip():
        return "Please enter a prompt or code."
    messages = [
        {"role": "system", "content": TASK_PROMPTS[task]},
        {"role": "user", "content": prompt},
    ]
    out = pipe(messages, max_new_tokens=512)
    return out[0]["generated_text"][-1]["content"]

with gr.Blocks(title="CodeLlama Code Assistant") as demo:
    gr.Markdown("# 🤖 CodeLlama Code Assistant")
    gr.Markdown("Gradio version for Hugging Face - model runs inside Space, no API cost")
    task = gr.Dropdown(label="Task type", choices=list(TASK_PROMPTS.keys()), value="Generate Code")
    prompt = gr.Textbox(label="Code or prompt", lines=12, placeholder="Enter code or describe code to generate...")
    btn = gr.Button("Generate Response", variant="primary")
    output = gr.Markdown(label="CodeLlama Output")
    btn.click(fn=generate_response, inputs=[task, prompt], outputs=output)

if __name__ == "__main__":
    demo.launch()
