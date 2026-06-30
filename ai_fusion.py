import os
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from langchain_community.llms import Ollama
from sse_starlette.sse import EventSourceResponse

app = FastAPI()

EXPERT_MODELS = [
    "qwen3:0.8b",
    "gemma4:e2b",
    "qwen2.5-coder:1.5b",
    "qwen3:2b"
]
JUDGE_MODEL = "deepseek-r1:8b"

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
        
        # 1. Loop over individual models sequentially to secure local VRAM
        for model_name in EXPERT_MODELS:
            # Emit "started" flag to show which panel is lighting up
            yield {"event": "status", "data": json.dumps({"model": model_name, "stage": "processing"})}
            
            try:
                llm = Ollama(model=model_name)
                resp = await llm.ainvoke(prompt)
                responses[model_name] = resp
            except Exception as e:
                responses[model_name] = f"[Inference Error: {str(e)}]"
            
            # Instantly push this specific expert's response to its side column block
            yield {"event": "expert_done", "data": json.dumps({"model": model_name, "text": responses[model_name]})}
            await asyncio.sleep(0.1)

        # 2. Setup structural merge criteria for judge execution
        yield {"event": "status", "data": json.dumps({"model": JUDGE_MODEL, "stage": "judging"})}
        
        judge_prompt = f"""
        You are an expert judge. Review the user's original prompt and the 4 separate AI responses provided below. 
        Synthesize them into a single, cohesive, high-quality response. 
        Eliminate contradictions, correct flaws, and extract the best aspects of each model's output.
        
        USER PROMPT: {prompt}
        
        RESPONSE 1 (Qwen3.5 0.8B): {responses.get('qwen3:0.8b', '')}
        RESPONSE 2 (Gemma4 E2B): {responses.get('gemma4:e2b', '')}
        RESPONSE 3 (Qwen2.5 Coder 1.5B): {responses.get('qwen2.5-coder:1.5b', '')}
        RESPONSE 4 (Qwen3.5 2B): {responses.get('qwen3:2b', '')}
        
        FINAL SYNTHESIZED ANSWER:
        """
        
        try:
            judge_llm = Ollama(model=JUDGE_MODEL)
            final_answer = await judge_llm.ainvoke(judge_prompt)
            yield {"event": "judge_done", "data": json.dumps({"text": final_answer})}
        except Exception as e:
            yield {"event": "judge_done", "data": json.dumps({"text": f"❌ Synthesis Error: {str(e)}"})};

    return EventSourceResponse(event_generator())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)