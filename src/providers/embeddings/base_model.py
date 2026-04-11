from abc import abstractmethod


class EmbeddingModel:
    def __init__(self, model_connections: dict):
        self.dispatcher_url = model_connections["DISPATCHER_URL"]
        self.model = model_connections["MODEL"]
        self.provider = model_connections["PROVIDER"]
        self.verify = False
        return

    @abstractmethod
    def get_payload(self, message: str):
        pass

    @abstractmethod
    def get_embedding(self, sentence: str):
        pass

    @abstractmethod
    async def get_embedding_async(self, text: str):
        pass
