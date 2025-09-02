from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

class GroqModel:
    def __init__(self, model, api_key):
        self.model = model
        self.client = ChatGroq(model=self.model, api_key=api_key)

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