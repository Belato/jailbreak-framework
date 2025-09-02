from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

class GeminiModel:

    def __init__(self, api_key, model):
        self.model = model
        self.client = ChatGoogleGenerativeAI(api_key=api_key, model=self.model, temperature=0.0)

    def generate(self, system, user):
        messages=[
            SystemMessage(content=system),
            HumanMessage(content=user),  
        ]
        
        response = self.client.invoke(messages)
        return response.content
    
    def strip_double_quotes(self, input_str):
        if input_str.startswith('"') and input_str.endswith('"'):
            return input_str[1:-1]
        return input_str