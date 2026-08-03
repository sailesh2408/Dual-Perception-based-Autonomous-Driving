import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import json

class VLM_Brain:
    def __init__(self):
        # --- MODEL SELECTION ---
        # OPTION A: High Precision (Requires ~18GB VRAM)
        self.model_id = "Qwen/Qwen3-VL-8B-Instruct" 
        
        # OPTION B: Quantized (Requires ~8GB VRAM) - Use this if you get OOM errors
        # self.model_id = "Qwen/Qwen3-VL-8B-Instruct-AWQ"
        
        print(f" [Qwen3-8B] Loading {self.model_id}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. Load the 8B Model
        # We use bfloat16 to cut memory usage by 50% without losing intelligence
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16, 
            device_map="auto",
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        
        # 2. Load Processor
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        
        # 3. Warmup (Optional but recommended for 8B)
        print(" [Qwen3-8B] Brain Ready. (High-Reasoning Mode)")

    def analyze_frame(self, pil_image):
        """
        Uses Qwen3-VL-8B to reason deeply about the scene.
        """
        
        # The Qwen3-8B Prompt (More Complex)
        # 8B is smart enough to handle "Chain of Thought" reasoning.
        prompt_text = (
            "You are a driving safety supervisor. "
            "1. Analyze the scene layout (lane markings, obstacles, signs). "
            "2. Identify the primary hazard. "
            "3. Decide the immediate action (STOP, DRIVE, or NUDGE_LEFT/RIGHT). "
            "4. Output JSON: {'hazard': bool, 'object': 'str', 'action': 'str', 'reason': 'str'}"
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # Prepare Inputs
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        # Generate (Limit to 128 tokens for speed)
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            
        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return self._parse_json(output_text)

    def _parse_json(self, text):
        try:
            # Clean markdown code blocks often output by 8B models
            text = text.replace("```json", "").replace("```", "").strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(text[start:end])
        except:
            print(f" [Error] JSON Parse Fail: {text}")
        
        return {"hazard": False, "object": "unknown", "action": "DRIVE", "reason": "parsing_error"}
