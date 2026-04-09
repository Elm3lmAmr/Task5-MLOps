import gradio as gr
import ollama

# Set the local model you want to use here
# Make sure to run `ollama pull codellama:7b-instruct` before running this app
MODEL_NAME = "codellama:7b-instruct"

def chat_with_ollama(message, history):
    messages = []
    
    # Format previous history
    # Gradio history is typically a list of lists: [[user_msg, bot_msg], ...]
    if history:
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})
            
    # Append current user message
    messages.append({"role": "user", "content": message})
    
    try:
        # Stream the response from local Ollama model
        response = ollama.chat(model=MODEL_NAME, messages=messages, stream=True)
        
        reply = ""
        for chunk in response:
            reply += chunk['message']['content']
            yield reply
            
    except Exception as e:
        yield f"⚠️ Error: Could not connect to Ollama. Make sure Ollama is installed and running, and the '{MODEL_NAME}' model is pulled. Details: {str(e)}"

# Define the Gradio ChatInterface
demo = gr.ChatInterface(
    fn=chat_with_ollama,
    title="Local AI Assistant",
    description=f"A specialized AI assistant running locally using {MODEL_NAME} via Ollama.",
    examples=[
        "Write a Python script to reverse a string.",
        "Explain how a decision tree works.",
        "Write a function to calculate the Fibonacci sequence."
    ],
    theme="soft"
)

if __name__ == "__main__":
    # Launch the Gradio app
    demo.launch()
