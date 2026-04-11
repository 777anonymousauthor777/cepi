class EmbeddingCreationError(ValueError):
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
