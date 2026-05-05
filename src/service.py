import torch
from src.model.blip_model import BLIPCaptioner

class CaptionService:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_wrapper = BLIPCaptioner()

    def generate_caption(self, image):
        return self.model_wrapper.generate(image)
