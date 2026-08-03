import torch
import json
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from config import TOP_N


class VLM_Brain:
    def __init__(self):
        self.model_id = "Qwen/Qwen3-VL-2B-Thinking"
        print(f"[Qwen3-Brain] Loading {self.model_id}...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model.eval()

        print("[Qwen3-Brain] Ready.")

    def analyze_frame(self, pil_image):
        prompt = (
            "You are the trajectory selector for a self-driving car.\n"
            f"The image shows {TOP_N} candidate driving paths drawn as numbered "
            "coloured lines (1 is the planner's preferred path, green).\n"
            "Your job: choose the SAFEST sensible numbered path, or override to a "
            "full stop if every path is unsafe (pedestrian/vehicle/obstacle in the way).\n\n"
            "Respond with ONLY valid JSON. No markdown. No explanations.\n"
            "{\n"
            '  "risk_score": number (0-10),\n'
            f'  "candidate_pick": integer (1-{TOP_N}),\n'
            '  "override": one of ["NONE","STOP"],\n'
            '  "reason": string\n'
            "}\n\n"
            "Rules:\n"
            "- Empty, clear road -> risk_score <= 2, override NONE, pick 1.\n"
            "- Pick the numbered path that best avoids hazards and stays on the road.\n"
            "- If a hazard blocks all paths -> override STOP and risk_score >= 8.\n"
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt}
            ]
        }]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
            )

        out = out[:, inputs.input_ids.shape[1]:]
        decoded = self.processor.batch_decode(
            out, skip_special_tokens=True
        )[0]

        return self._parse_json(decoded)

    def _parse_json(self, text):
        try:
            text = text.replace("```json", "").replace("```", "").strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            data = json.loads(text[start:end])

            data["risk_score"] = int(max(0, min(10, data.get("risk_score", 2))))

            pick = data.get("candidate_pick", 1)
            try:
                pick = int(pick)
            except (TypeError, ValueError):
                pick = 1
            data["candidate_pick"] = max(1, min(TOP_N, pick))

            override = str(data.get("override", "NONE")).upper()
            data["override"] = "STOP" if override == "STOP" else "NONE"

            data.setdefault("reason", "")
            return data

        except Exception as e:
            print("\n[VLM JSON ERROR]")
            print(text)
            print(e)

            return {
                "risk_score": 2,
                "candidate_pick": 1,
                "override": "NONE",
                "reason": "Parser fallback",
            }
