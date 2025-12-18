from dotenv import load_dotenv
import os

load_dotenv()

print(os.getenv("GROQ_API_KEY"))  # should print key
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

response = llm.invoke("mumbai indians captain name?")
print(response.content)


           