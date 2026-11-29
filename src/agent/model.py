from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model(
    model="gemini-3.5-flash-lite",
    model_provider="google_genai",
    temperature=0.2,
)