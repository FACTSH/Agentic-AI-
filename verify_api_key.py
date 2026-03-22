#!/usr/bin/env python3
"""
Quick API key verification script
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


print("=" * 80)
print("GEMINI API KEY VERIFICATION")
print("=" * 80)

# Check if key is set
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print("\n❌ GEMINI_API_KEY environment variable is not set!")
    print("\nTo set it, run:")
    print("  export GEMINI_API_KEY='your-api-key-here'")
    exit(1)

print(f"\n✓ API key found (length: {len(api_key)} characters)")
print(f"  Key preview: {api_key[:10]}...{api_key[-4:]}")

# Try to configure and make a simple call
try:
    genai.configure(api_key=api_key)
    print("\n✓ API key configured successfully")
    
    # Try the simplest model name
    print("\nTesting with gemini-2.5-flash model...")
    model = genai.GenerativeModel('gemini-2.5-flash')

    print("Making test call...")
    response = model.generate_content(
        "Reply with only the word 'SUCCESS'",
        generation_config=genai.GenerationConfig(
            temperature=0,
            max_output_tokens=10
        )
    )

    response_text = get_response_text(response)
    if response_text:
        print(f"\n✅ SUCCESS! API key is working!")
        print(f"   Response: {response_text.strip()}")
        print(f"\n✓ You can now use the LLM service")
    else:
        print(f"\n⚠️  API returned empty response")
        
except Exception as e:
    error_msg = str(e)
    print(f"\n❌ ERROR: {error_msg}")
    
    if "404" in error_msg:
        print("\n💡 Tip: Your API key might not have access to this model.")
        print("   Try getting a new key from: https://aistudio.google.com/app/apikey")
    elif "429" in error_msg or "quota" in error_msg.lower():
        print("\n💡 Tip: You've exceeded your API quota.")
        print("   Check usage at: https://ai.dev/rate-limit")
    elif "403" in error_msg or "permission" in error_msg.lower():
        print("\n💡 Tip: Your API key doesn't have permission.")
        print("   Create a new key at: https://aistudio.google.com/app/apikey")
    else:
        print("\n💡 Tip: There might be an issue with your API key or network.")

print("\n" + "=" * 80)
