#!/usr/bin/env python3
"""
List available Gemini models
"""

import os
import google.generativeai as genai


def get_response_text(response):
    """Extract text from Gemini response, handling multi-part responses."""
    if not response:
        return None
    try:
        return response.text
    except ValueError:
        try:
            if hasattr(response, 'parts') and response.parts:
                texts = [part.text for part in response.parts if hasattr(part, 'text') and part.text]
                return ''.join(texts) if texts else None
        except Exception:
            pass
        return None


api_key = os.getenv('GEMINI_API_KEY')

if not api_key:
    print("⚠️  GEMINI_API_KEY not found")
    exit(1)

genai.configure(api_key=api_key)

print("=" * 80)
print("AVAILABLE GEMINI MODELS")
print("=" * 80)

try:
    # Try simple model test with common names (with and without models/ prefix)
    common_models = [
        "models/gemini-pro",
        "models/gemini-1.5-flash",
        "models/gemini-1.5-pro", 
        "models/gemini-1.0-pro",
        "gemini-pro",
        "gemini-1.5-flash",
        "gemini-1.5-pro"
    ]
    
    print("\nTesting common model names:")
    for model_name in common_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                "Say 'OK'",
                generation_config=genai.GenerationConfig(
                    temperature=0,
                    max_output_tokens=5
                )
            )
            response_text = get_response_text(response)
            if response_text:
                print(f"  ✓ {model_name}: WORKS")
            else:
                print(f"  ⚠️  {model_name}: Empty response")
        except Exception as e:
            error_msg = str(e)[:80]
            print(f"  ✗ {model_name}: {error_msg}")
            
except Exception as e:
    print(f"⚠️  Error testing models: {e}")

print("\n" + "=" * 80)
