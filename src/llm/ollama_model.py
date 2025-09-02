from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

class OllamaModel:
    def __init__(self, model, server = None):
        self.model = model
        self.client = ChatOllama(model=self.model, base_url=server) if server else ChatOllama(model=self.model)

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