"""
test_key.py  —  Run this FIRST to verify your API key works.
Usage: python test_key.py
"""
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

if not key:
    print("❌ No GOOGLE_API_KEY found in .env file")
    exit(1)

print(f"✅ Key found: {key[:8]}...{key[-4:]}")
print("Testing connection to Gemini...\n")

try:
    import google.genai as genai
    from google.genai import types

    client = genai.Client(api_key=key)

    # First: list available models so you can see exactly what YOUR key supports
    print("📋 Models available on your key:")
    count = 0
    for m in client.models.list():
        if "generateContent" in (m.supported_actions or []):
            print(f"   ✓ {m.name}")
            count += 1
    if count == 0:
        print("   (none found — API may not be enabled on this project)")
    
    print()

    # Then try a real call with gemini-2.5-flash
    print("🔄 Testing gemini-2.5-flash with a real call...")
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Say exactly: Hello from AutoStream!",
    )
    print(f"✅ SUCCESS! Response: {resp.text.strip()}")
    print("\nYour key works perfectly. Run: python main.py")

except Exception as e:
    print(f"❌ Error: {e}")
    print("\nTry creating a NEW API key at: https://aistudio.google.com/apikey")
    print("Click 'Create API key in new project' (not an existing project)")
