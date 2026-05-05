from transformers import BlipProcessor, BlipForConditionalGeneration

class BLIPCaptioner:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)

    def generate(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        output = self.model.generate(**inputs, max_length=50)
        return self.processor.decode(output[0], skip_special_tokens=True)
