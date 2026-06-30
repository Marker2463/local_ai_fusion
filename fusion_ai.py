import os
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from openai import AsyncOpenAI
from langchain_community.llms import Ollama
from sse_starlette.sse import EventSourceResponse

app = FastAPI()

# 1. Connect to LM Studio's local developer server for the fast experts
lm_studio_client = AsyncOpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio")

# Explicit string tags matching your local LM Studio active inventory names
LM_STUDIO_EXPERTS = [
    "nvidia/nemotron-3-nano-4b",
    "google/gemma-4-e2b",
    "qwen/qwen3-1.7b",
    "liquid/lfm2.5-1.2b"
]

# 2. Assign the heavy-weight anchor model running inside Ollama as Supreme Judge
OLLAMA_JUDGE_MODEL = "optimized_judge"

class PromptRequest(BaseModel):
    prompt: str

@app.get("/", response_class=HTMLResponse)
async def get_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/stream-fusion")
async def stream_fusion_endpoint(prompt: str):
    async def event_generator():
        responses = {}
        
        # STAGE 1: Poll LM Studio experts sequentially
        for model_name in LM_STUDIO_EXPERTS:
            yield {"event": "status", "data": json.dumps({"model": model_name, "stage": "processing", "engine": "LM Studio"})}
            
            try:
                completion = await lm_studio_client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7
                )
                responses[model_name] = completion.choices[0].message.content
            except Exception as e:
                responses[model_name] = f"[LM Studio Error tracking {model_name}: {str(e)}]"
            
            yield {"event": "expert_done", "data": json.dumps({"model": model_name, "text": responses[model_name]})}
            await asyncio.sleep(0.1)

        # STAGE 2: Route all expert inputs directly to the Ollama 8B Judge
        yield {"event": "status", "data": json.dumps({"model": OLLAMA_JUDGE_MODEL, "stage": "judging", "engine": "Ollama"})}
        
        judge_prompt = f"""
        You are a supreme scientific and logical judge. 
        Review the user's original prompt and the 4 cross-model expert responses generated from our matrix below.
        Identify and eliminate any factual hallucinations, errors in physics, or coding syntax mistakes made by the smaller experts.
        Synthesize their insights into a definitive, highly accurate consensus response.
        
        USER PROMPT: {prompt}
        
        EXPERT 1 (Nemotron 4B): {responses.get('nvidia/nemotron-3-nano-4b', '')}
        EXPERT 2 (Gemma4 E2B): {responses.get('google/gemma-4-e2b', '')}
        EXPERT 3 (Qwen3 1.7B): {responses.get('qwen/qwen3-1.7b', '')}
        EXPERT 4 (Liquid 1.2B): {responses.get('liquid/lfm2.5-1.2b', '')}
        
        SUPREME REASONING & FUSED consensus ANSWER:
        """
        
        try:
            # Initialize Ollama framework link directly
            judge_llm = Ollama(model=OLLAMA_JUDGE_MODEL)
            final_answer = await judge_llm.ainvoke(judge_prompt)
            yield {"event": "judge_done", "data": json.dumps({"text": final_answer})}
        except Exception as e:
            yield {"event": "judge_done", "data": json.dumps({"text": f"❌ Ollama Hybrid Judge Error: {str(e)}"})};

    return EventSourceResponse(event_generator())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)