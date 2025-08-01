# vision_analysis_tool.py
import base64
import requests
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from typing import Type

class VisionAnalysisInput(BaseModel):
    image_url: str = Field(..., description="URL of the image to analyze")
    prompt: str = Field(..., description="Analysis instructions for the vision model")

class VisionAnalysisTool(BaseTool):
    name: str = "Vision Analysis Tool"  # Added type annotation
    description: str = "Analyzes images using GPT-4 Vision API"  # Added type annotation
    args_schema: Type[BaseModel] = VisionAnalysisInput  # Added type annotation

    def _run(self, image_url: str, prompt: str) -> str:
        try:
            # Download image
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()
            
            # Encode image
            base64_image = base64.b64encode(response.content).decode("utf-8")
            
            # Call OpenAI Vision API
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.get_openai_api_key()}"
            }
            
            payload = {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 2000
            }
            
            api_response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload
            )
            api_response.raise_for_status()
            
            return api_response.json()["choices"][0]["message"]["content"]
            
        except Exception as e:
            return f"Vision analysis failed: {str(e)}"

    def get_openai_api_key(self):
        # Get from environment variable
        import os
        return os.environ["OPENAI_API_KEY"]