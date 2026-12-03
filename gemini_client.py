
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types,errors


FREE_TIER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
    "gemini-3.1-flash-lite",
]


def create_client():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    http_options = types.HttpOptions(
        timeout=20_000,
        retry_options=types.HttpRetryOptions(
            attempts=1
        )
    )

    return genai.Client(
        api_key=api_key,
        http_options=http_options
    )


def discover_free_tier_models(client):
    available_models = []

    for model in client.models.list():
        model_name = model.name.replace("models/", "")
        supported_actions = model.supported_actions or []

        if (
            model_name in FREE_TIER_MODELS
            and "generateContent" in supported_actions
        ):
            available_models.append(model_name)

    # Preserve our preferred model order
    return [
        name for name in FREE_TIER_MODELS
        if name in available_models
    ]


def generate_with_fallback(client, prompt):

    available_models = discover_free_tier_models(client)

    if not available_models:
        raise RuntimeError(
            "No supported free-tier generation models found"
        )

    MAX_MODEL_ATTEMPTS = 3

    for model_name in available_models[:MAX_MODEL_ATTEMPTS]:
        try:
            print(f"Trying model: {model_name}")

            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            if not response.text:
                raise RuntimeError(
                    f"{model_name} returned an empty response"
                )

            print(f"Successful model: {model_name}")

            return {
                "text": response.text,
                "model": model_name
            }

        except TimeoutError:
            print(
                f"{model_name} timed out. Trying fallback..."
            )
            continue

        except errors.APIError as error:
            if error.code in (408, 429, 500, 502, 503, 504):
                print(
                    f"{model_name} unavailable "
                    f"(HTTP {error.code}). Trying fallback..."
                )
                continue

            raise

    raise RuntimeError(
        "All discovered free-tier models failed."
    )
