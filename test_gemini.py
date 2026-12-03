import os
from dotenv import load_dotenv
from gemini_client import (
    create_client,
    generate_with_fallback
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    print("Gemini API key loaded successfully")
else:
    print("Gemini API key missing")


client = create_client()

prompt = """
Explain in three bullet points:
"""

result = generate_with_fallback(client, prompt)

print("\nModel used:", result["model"])
print("\nGemini response:\n")
print(result["text"])
