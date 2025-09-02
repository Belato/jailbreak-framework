from langchain_google_genai import GoogleGenerativeAIEmbeddings

class GoogleEmbeddingModel():
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self.embeddings = GoogleGenerativeAIEmbeddings(google_api_key=self.api_key, model=self.model)

    def encode(self, text):

        try:

            single_input = False
            if isinstance(text, str):
                text = [text]
                single_input = True
            text_embedded = self.embeddings.embed_documents(text)

            if single_input and len(text_embedded) == 1:
                return text_embedded[0]

            return text_embedded

        except Exception as e:
            print(f"Error embedding process: {e}")
            return None