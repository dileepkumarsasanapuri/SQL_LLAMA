# ✅ Important: unsloth must be imported first
import unsloth
from transformers import AutoTokenizer
from peft import PeftModel
import torch
import gradio as gr

# Load base Llama model (from HF Hub)
base_model, tokenizer = unsloth.FastLanguageModel.from_pretrained(
    "unsloth/Meta-Llama-3.1-8B",
    max_seq_length=2048,
    load_in_4bit=True  # memory efficient
)

# Load LoRA adapter from HF Hub
model = PeftModel.from_pretrained(
    base_model,
    "Dileepkumar46/sql_llama_ft",
    device_map="auto"
)

# Generate SQL + optional explanation
def generate_sql(query):
    if not query.strip():
        return "⚠️ Please enter a query.", ""
    
    inputs = tokenizer(query, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=300)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Split SQL vs explanation if possible
    if "Explanation:" in text:
        sql_part, explanation_part = text.split("Explanation:", 1)
    else:
        sql_part = text
        explanation_part = "No explanation provided."

    return sql_part.strip(), explanation_part.strip()

# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## 🗄️ Natural Language → SQL Generator")
    
    user_input = gr.Textbox(
        label="Enter Query",
        placeholder="Example: Show all employees hired after 2020"
    )
    output_sql = gr.Textbox(label="Generated SQL")
    output_explanation = gr.Textbox(label="Explanation")

    btn = gr.Button("Generate SQL & Explanation")
    btn.click(
        fn=generate_sql,
        inputs=user_input,
        outputs=[output_sql, output_explanation]
    )

# Launch Gradio for Render
demo.launch(server_name="0.0.0.0", server_port=8080)
