import os
import io
import json
from PIL import Image
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported (JPEG/PNG).")
    
    # Read file bytes and convert to PIL Image for Gemini
    image_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file format.")
    
    if not os.environ.get("GEMINI_API_KEY"):
        return JSONResponse(status_code=500, content={"error": "API Key not configured. Please add GEMINI_API_KEY to your .env file."})

    # Gemini Vision Integration
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        prompt = """
        You are a world-class, brilliant radiology assistant. Carefully analyze the provided medical image.
        Identify the modality (e.g., Chest X-Ray, Brain MRI) and the primary diagnosis.
        
        You MUST respond ONLY with a valid JSON object. Do not include markdown formatting or backticks.
        The JSON must contain the exact following keys:
        {
            "finding": "String format: '[Modality] - [Diagnosis]'",
            "confidence": 0.95, // Float between 0.0 and 1.0
            "priority": "CRITICAL", // Must be "CRITICAL", "URGENT", or "ROUTINE" based on severity
            "summary": "A concise 2-3 line professional clinical overview."
        }
        """
        
        response = model.generate_content(
            [prompt, img],
            generation_config=genai.types.GenerationConfig(temperature=0.1),
            request_options={"timeout": 60}
        )
        
        response_text = response.text.strip()
        
        # Clean up any markdown blocks if the model includes them despite instructions
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        data = json.loads(response_text)
        
        return JSONResponse(status_code=200, content={
            "finding": data.get("finding", "Unknown Finding"),
            "confidence": data.get("confidence", 0.0),
            "priority": data.get("priority", "ROUTINE"),
            "summary": data.get("summary", "No summary provided.")
        })
        
    except Exception as e:
        print(f"Server Error during Gemini Request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok"}

