# main.py
import os,torch
from fastapi import FastAPI, HTTPException, Depends, Body
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv

# Load env vars
load_dotenv()

app = FastAPI(title="Gemma API", version="1.0")

# --- Azure Blob setup ---
connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
container_name = os.getenv("AZURE_CONTAINER") #, "gemmamodel")
blob_name = os.getenv("AZURE_MODEL_BLOB") #, "gemma-model")  # can be folder or file

# Local cache folder
os.makedirs("./models", exist_ok=True)
local_model_path = "./models/gemma"

# --- Download model if not cached ---
def download_model_from_blob():
    if os.path.exists(local_model_path) and os.listdir(local_model_path):
        print("✅ Model already cached locally.")
        return

    # print("⬇️ Downloading model from Azure Blob Storage...")
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)
    container_client = blob_service_client.get_container_client(container_name)

    os.makedirs(local_model_path, exist_ok=True)

    # Download all blobs inside model folder (weights, config, tokenizer files)
    for blob in container_client.list_blobs(name_starts_with=blob_name):
        blob_client = container_client.get_blob_client(blob)
        local_file = os.path.join(local_model_path, os.path.basename(blob.name))

        with open(local_file, "wb") as f:
            f.write(blob_client.download_blob().readall())
        print(f"Downloaded {blob.name} → {local_file}")

    # print("✅ Model downloaded successfully.")

# --- Load Hugging Face pipeline ---
print("⚡ Initializing model...")
download_model_from_blob()
tokenizer = AutoTokenizer.from_pretrained(local_model_path)
model = AutoModelForCausalLM.from_pretrained(local_model_path)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

print("Model loaded and API ready.")

# --- API Schemas ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = "gemma"
    messages: list[ChatMessage]
    max_tokens: int = 200
    temperature: float = 0.7

class ChatResponse(BaseModel):
    id: str
    object: str
    model: str
    choices: list

# --- API Endpoints ---
@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat_completions(request: ChatRequest):
    try:
        # Build prompt from messages
        user_prompt = "\n".join([f"{m.role}: {m.content}" for m in request.messages])

        # Run model
        output = generator(
            user_prompt,
            max_length=request.max_tokens,
            do_sample=True,
            temperature=request.temperature,
        )

        reply = output[0]["generated_text"]

        return {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": request.model,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": len(user_prompt.split()),
        "completion_tokens": len(reply.split()),
        "total_tokens": len(user_prompt.split()) + len(reply.split())
    }
}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class SummarizeRequest(BaseModel):
    text: str  # Input text

@app.post("/summarize/")
async def summarize(req: SummarizeRequest):
    inputs = tokenizer(req.text, return_tensors="pt", truncation=True).to(model.device)

    # Basic summarization by prompting the model
    prompt = f"Summarize the following text:\n\n{req.text}\n\nSummary:"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=200,
            temperature=0.1,
            top_p=0.9,
            do_sample=True
        )

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"summary": summary}

@app.get("/")
def root():
    return {"message": "🚀 Gemma API is running!"}
