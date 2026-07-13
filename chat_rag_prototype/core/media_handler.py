import base64
import requests
import pytesseract
from PIL import Image


def describe_image(image_path: str, use_vlm: bool, ollama_model: str = "llava") -> str:
    """
    Returns a one-paragraph description of an image using either an Ollama VLM or OCR.

    Args:
        image_path (str): The file path to the image.
        use_vlm (bool): If True, uses Ollama vision model; if False, uses pytesseract OCR.
        ollama_model (str): The Ollama model to query (default is "llava").

    Returns:
        str: The image description, or extracted OCR text, or an empty string on failure.
    """
    try:
        if use_vlm:
            # Read and encode the image to base64
            with open(image_path, "rb") as image_file:
                image_b64 = base64.b64encode(image_file.read()).decode('utf-8')

            # Prepare payload for Ollama
            payload = {
                "model": ollama_model,
                "prompt": "Describe this image in one paragraph.",
                "images": [image_b64],
                "stream": False
            }

            # Call Ollama's local API endpoint
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            response.raise_for_status()

            return response.json().get("response", "").strip()

        else:
            # Fall back to OCR using pytesseract
            with Image.open(image_path) as img:
                extracted_text = pytesseract.image_to_string(img).strip()
            return f"[OCR text]: {extracted_text}"

    except Exception:
        # Catch any exception (File not found, API offline, Tesseract missing, etc.)
        return ""