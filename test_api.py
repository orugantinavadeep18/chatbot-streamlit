import os
from dotenv import load_dotenv
from google import genai

# Load environment
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    print("❌ No API key found!")
    exit(1)

print("=" * 80)
print("🔍 DISCOVERING AVAILABLE GEMINI MODELS")
print("=" * 80)

try:
    client = genai.Client(api_key=API_KEY)
    
    print("\n✅ Client initialized successfully\n")
    print("📋 Listing all available models...\n")
    print("-" * 80)
    
    # List all models
    models = client.models.list()
    
    generate_models = []
    
    for model in models:
        # Check if model supports generateContent
        if hasattr(model, 'supported_generation_methods'):
            if 'generateContent' in model.supported_generation_methods:
                generate_models.append(model.name)
                print(f"✅ {model.name}")
                if hasattr(model, 'display_name'):
                    print(f"   Display: {model.display_name}")
                if hasattr(model, 'description'):
                    desc = model.description[:100] + "..." if len(model.description) > 100 else model.description
                    print(f"   Info: {desc}")
                print()
    
    print("-" * 80)
    print(f"\n🎯 Found {len(generate_models)} models that support generateContent:\n")
    
    for model in generate_models:
        print(f"  • {model}")
    
    print("\n" + "=" * 80)
    print("💡 Use these model names in your AVAILABLE_MODELS list")
    print("=" * 80)
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()