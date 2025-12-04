import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
import time
from PIL import Image
import json
import re
import gc
from pathlib import Path
from datetime import datetime
from enum import Enum
import fitz  # PyMuPDF
from typing import List, Dict, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProcessingStatus(Enum):
    DOWNLOADING = "DOWNLOADING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class PDFClassifier:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", hot_folder: str = "./samples"):
        self.model_id = model_id
        self.hot_folder = Path(hot_folder)
        self.hot_folder.mkdir(exist_ok=True)
        
        logger.info(f"Loading model {model_id} with 4-bit quantization...")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        try:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
                attn_implementation="flash_attention_2",
            )
        except Exception as e:
            logger.warning(f"4-bit load failed: {e}. Fallback to float16.")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="flash_attention_2",
            )
        
        self.processor = AutoProcessor.from_pretrained(model_id)
        # Increase model max length config to ensure it allows long generations
        self.model.generation_config.max_length = 32768
        logger.info("Model loaded successfully")
    
    def extract_images_from_pdf(self, pdf_path: Path, head: int = 5, mid: int = 10, tail: int = 5) -> List[Image.Image]:
        """
        Smart sampling maintained at user request: 5 Head, 10 Mid, 5 Tail.
        """
        logger.info(f"Extracting images from {pdf_path.name}...")
        
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        images = []
        
        head_pages = list(range(min(head, total_pages)))
        tail_pages = list(range(max(0, total_pages - tail), total_pages))
        
        mid_start = head
        mid_end = max(head, total_pages - tail)
        # Ensure we don't divide by zero if document is short
        mid_range = mid_end - mid_start
        if mid_range > 0:
            mid_step = max(1, mid_range // mid)
            mid_pages = list(range(mid_start, mid_end, mid_step))[:mid]
        else:
            mid_pages = []
        
        sampled_pages = sorted(set(head_pages + mid_pages + tail_pages))
        logger.info(f"Sampling {len(sampled_pages)} pages from {total_pages} total.")
        
        for page_num in sampled_pages:
            page = doc[page_num]
            # Matrix 1.5 ~= 800-1000px width usually
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Resize to 512px to manage token usage with 20 images
            # With 20 images, 768px might overflow context or VRAM on smaller cards.
            # 512px is safer for this high page count.
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            images.append(img)
        
        doc.close()
        return images
    
    def classify_images(self, images: List[Image.Image]) -> Dict[str, any]:
        """Classify images using Qwen model with robust JSON handling"""
        logger.info(f"Classifying {len(images)} images...")
        
        prompt = """Analyze the provided content to extract distinct events and classify them.

1. extraction: Identify all events. For each event, extract the 'name', 'date', and 'time'.
2. reasoning: briefly explain WHY these events fall into specific categories.
3. classification: Determine exactly 3 primary categories.
4. secondary_classification: Generate 3 additional distinct categories.
5. description: Write a brief 1-sentence description.

Output strictly as JSON:
{
  "events": [{"name": "string", "date": "string", "time": "string"}],
  "reasoning": "string",
  "categories": ["string", "string", "string"],
  "other_categories": ["string", "string", "string"],
  "description": "string"
}"""
        
        content = []
        # SEND ALL IMAGES (Removed the [:6] limit)
        for img in images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})
        
        messages = [{"role": "user", "content": content}]
        
        inputs = self.processor.apply_chat_template(
            messages, 
            tokenize=True, 
            add_generation_prompt=True, 
            return_tensors="pt", 
            return_dict=True
        ).to(self.model.device)
        
        start = time.time()
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=4096, # INCREASED: Prevents "Unterminated string" on long lists
                use_cache=True,
                do_sample=False,
                temperature=0.1
            )
        
        generation_time = round(time.time() - start, 1)
        
        output_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        
        return self._parse_classification(output_text, generation_time)
    
    def _repair_json(self, json_str: str) -> str:
        """Attempt to repair truncated JSON strings"""
        json_str = json_str.strip()
        
        # If it doesn't end with '}', we assume it was cut off
        if not json_str.endswith('}'):
            # Check if we are inside a string
            if json_str.count('"') % 2 != 0:
                json_str += '"' # Close the open string
            
            # Check inside an array or object
            open_braces = json_str.count('{') - json_str.count('}')
            open_brackets = json_str.count('[') - json_str.count(']')
            
            # Rudimentary closing - order matters (LIFO ideally, but this is a heuristic)
            # Usually strict JSON ends with arrays then objects
            json_str += ']' * open_brackets
            json_str += '}' * open_braces
            
        return json_str

    def _parse_classification(self, output_text: str, generation_time: float) -> Dict[str, any]:
        try:
            # Extract JSON part
            if "```json" in output_text:
                json_str = output_text.split("```json")[1].split("```")[0].strip()
            elif "```" in output_text:
                json_str = output_text.split("```")[1].split("```")[0].strip()
            else:
                match = re.search(r'\{.*\}', output_text, re.DOTALL)
                if match:
                    json_str = match.group(0)
                else:
                    # If regex fails, maybe it started but didn't finish the closing brace
                    start_match = re.search(r'\{.*', output_text, re.DOTALL)
                    json_str = start_match.group(0) if start_match else output_text

            # Attempt to parse
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                logger.warning("JSON truncated. Attempting repair...")
                json_str_repaired = self._repair_json(json_str)
                data = json.loads(json_str_repaired)

            return {
                "events": data.get("events", []),
                "categories": data.get("categories", ["Uncategorized"]),
                "other_categories": data.get("other_categories", []),
                "description": data.get("description", "No description provided"),
                "reasoning": data.get("reasoning", ""),
                "raw_output": output_text,
                "generation_time": generation_time
            }
        except Exception as e:
            logger.error(f"JSON Parsing failed completely: {e}")
            return {
                "error": str(e), 
                "raw_output": output_text,
                "events": [], 
                "categories": ["Error"]
            }

    def process_pdf(self, pdf_path: Path) -> Dict[str, any]:
        torch.cuda.empty_cache()
        gc.collect()
        
        start_time = time.time()
        result = {
            "pdf_title": pdf_path.stem,
            "status": ProcessingStatus.PROCESSING.value,
            "events": [],
            "categories": None
        }
        
        try:
            logger.info(f"Processing PDF: {pdf_path.name}")
            images = self.extract_images_from_pdf(pdf_path)
            
            if not images:
                raise ValueError("No images extracted")
            
            classification = self.classify_images(images)
            
            total_time = round(time.time() - start_time, 1)
            result.update({
                "status": ProcessingStatus.COMPLETED.value if not classification.get("error") else ProcessingStatus.FAILED.value,
                "events": classification.get("events", []),
                "categories": classification.get("categories"),
                "other_categories": classification.get("other_categories"),
                "description": classification.get("description"),
                "processing_time": total_time
            })
            
            logger.info(f"✓ Completed: {pdf_path.name}")
            
        except Exception as e:
            logger.error(f"✗ Failed: {pdf_path.name} - {str(e)}")
            result.update({"status": ProcessingStatus.FAILED.value, "error": str(e)})
        
        return result

    def process_hot_folder(self, output_json: str = "classification_results.json"):
        pdf_files = list(self.hot_folder.glob("*.pdf"))
        if not pdf_files:
            return []
        
        results = []
        for pdf_path in pdf_files:
            results.append(self.process_pdf(pdf_path))
        
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        return results

def main():
    classifier = PDFClassifier(
        model_id="Qwen/Qwen2-VL-2B-Instruct", 
        hot_folder="./samples"
    )
    results = classifier.process_hot_folder()
    
    print("\n" + "="*60)
    print("CLASSIFICATION SUMMARY")
    print("="*60)
    for result in results:
        status_icon = "✓" if result["status"] == "COMPLETED" else "✗"
        cats = ", ".join(result.get('categories', ['N/A']) or [])
        event_count = len(result.get('events', []))
        print(f"{status_icon} {result['pdf_title']}: {cats} | {event_count} Events")
    print("="*60)

if __name__ == "__main__":
    main()