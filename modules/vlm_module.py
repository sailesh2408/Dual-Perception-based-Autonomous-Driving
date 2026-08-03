import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from transformers import BitsAndBytesConfig
from PIL import Image

class VLM_Brain:
    def __init__(self):
        print(" [VLM] Loading Qwen2-VL-2B Model... (This takes a minute)")
        
        # 1. Configure 4-bit Quantization (To save memory)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        # 2. Load the Model
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct",
            quantization_config=bnb_config,
            device_map="auto"
        )
        
        # 3. Load the Processor
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
        print(" [VLM] Model Loaded Successfully!")

    def analyze_frame(self, pil_image, prompt_text="Describe the traffic situation."):
        """
        Takes a PIL image and a text question, returns the AI's answer.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # Prepare inputs
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=[pil_image],
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to("cuda")

        # Generate output
        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        output_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        # Clean up the output to just get the assistant's reply
        # (The model returns the whole conversation, we just want the new part)
        response = output_text[0].split("assistant\n")[-1].strip()
        return response

# Simple test if run directly
if __name__ == "__main__":
    brain = VLM_Brain()
    print("Test passed: Brain is alive.")
