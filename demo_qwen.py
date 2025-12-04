import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import time
from PIL import Image
import json
import re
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
        
        logger.info(f"Loading model {model_id}...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        
        try:
            logger.info("Compiling model...")
            self.model = torch.compile(self.model)
        except Exception as e:
            logger.warning(f"Model compilation skipped: {e}")
        
        self.processor = AutoProcessor.from_pretrained(model_id)
        logger.info("Model loaded successfully")
    
    def extract_images_from_pdf(self, pdf_path: Path, head: int = 7, mid: int = 20, tail: int = 7) -> List[Image.Image]:
        """Smart sampling: extract head/mid/tail images from PDF (optimized for speed)"""
        # logger.info(f"Extracting images from {pdf_path.name}...")
        
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        images = []
        
        # Determine page indices to sample
        head_pages = list(range(min(head, total_pages)))
        tail_pages = list(range(max(0, total_pages - tail), total_pages))
        
        # Mid pages (avoid overlap with head/tail)
        mid_start = head
        mid_end = max(head, total_pages - tail)
        mid_step = max(1, (mid_end - mid_start) // mid) if mid_end > mid_start else 1
        mid_pages = list(range(mid_start, mid_end, mid_step))[:mid]
        
        sampled_pages = sorted(set(head_pages + mid_pages + tail_pages))
        # logger.info(f"Sampling {len(sampled_pages)} pages from {total_pages} total pages")
        
        for page_num in sampled_pages:
            page = doc[page_num]
            # Lower resolution for faster processing
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Resize to max 1080px on longest side
            img.thumbnail((1080, 1080), Image.Resampling.LANCZOS)
            images.append(img)
        
        doc.close()
        return images

    def _generate_response(self, images: List[Image.Image], prompt: str, max_tokens: int = 1024) -> tuple[str, float]:
        """Helper to run model generation"""
        content = []
        for img in images[:6]: # Limit to 6 images for speed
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
                max_new_tokens=max_tokens,
                use_cache=True
            )
        
        generation_time = round(time.time() - start, 1)
        
        output_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        
        return output_text, generation_time

    def _extract_json(self, text: str) -> Optional[str]:
        """Extract JSON string from text"""
        try:
            if "```json" in text:
                return text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                return text.split("```")[1].split("```")[0].strip()
            else:
                match = re.search(r'\{.*\}', text, re.DOTALL)
                if match:
                    return match.group(0)
                return text
        except:
            return None

    # --- STEP 1: CATEGORIZATION ---
    def classify_categories(self, images: List[Image.Image]) -> Dict[str, any]:
        """Step 1: Determine categories"""
        prompt = """Analyze the provided documents and determine the classification categories.
        
1. categories: Determine exactly 3 primary categories that describe the overall content. Ensure category names are distinct, single words, and highly relevant. Do not use 'other'.
2. other_categories: Generate 3 additional, distinct single-word categories not included in the primary set.

Output strictly as JSON:
{
  "categories": ["string", "string", "string"],
  "other_categories": ["string", "string", "string"]
}"""
        output_text, gen_time = self._generate_response(images, prompt, max_tokens=256)
        
        json_str = self._extract_json(output_text)
        try:
            data = json.loads(json_str)
            return {
                "categories": data.get("categories", ["Uncategorized"]),
                "other_categories": data.get("other_categories", []),
                "raw_output_step1": output_text,
                "time_step1": gen_time
            }
        except Exception as e:
            logger.error(f"Step 1 JSON Parse Error: {e}")
            return {
                "categories": ["Error"],
                "other_categories": [],
                "raw_output_step1": output_text,
                "time_step1": gen_time
            }

    # --- STEP 2: EVENT EXTRACTION ---
    def extract_events(self, images: List[Image.Image], categories: List[str]) -> Dict[str, any]:
        """Step 2: Extract events using context from Step 1"""
        cats_str = ", ".join(categories)
        prompt = f"""Analyze the provided documents. The content has been classified as: {cats_str}.

1. events: Identify all events. For each event, extract the 'name', 'date', and 'time'. If specific date or time is not present, use null.
2. description: Write a brief 1-sentence description of the events based on the classification.

Output strictly as JSON:
{{
  "events": [
    {{
      "name": "string",
      "date": "string or null",
      "time": "string or null"
    }}
  ],
  "description": "string"
}}"""
        output_text, gen_time = self._generate_response(images, prompt, max_tokens=1024)
        
        json_str = self._extract_json(output_text)
        try:
            data = json.loads(json_str)
            return {
                "events": data.get("events", []),
                "description": data.get("description", "No description"),
                "raw_output_step2": output_text,
                "time_step2": gen_time
            }
        except Exception as e:
            logger.error(f"Step 2 JSON Parse Error: {e}")
            return {
                "events": [],
                "description": "Error parsing events",
                "raw_output_step2": output_text,
                "time_step2": gen_time
            }

    def run_step1_batch(self, pdf_files: List[Path]) -> List[Dict]:
        """Run Step 1 for all files"""
        results = []
        logger.info(f"--- STARTING STEP 1: CATEGORIZATION ({len(pdf_files)} files) ---")
        
        for pdf_path in pdf_files:
            logger.info(f"Step 1 Processing: {pdf_path.name}")
            try:
                images = self.extract_images_from_pdf(pdf_path)
                if not images:
                    raise ValueError("No images")
                
                res = self.classify_categories(images)
                
                # Store minimal info needed for Step 2
                results.append({
                    "pdf_path": str(pdf_path),
                    "pdf_title": pdf_path.stem,
                    "categories": res["categories"],
                    "other_categories": res["other_categories"],
                    "step1_time": res["time_step1"],
                    "status": "STEP1_DONE"
                })
                logger.info(f"  -> Categories: {res['categories']}")
                
            except Exception as e:
                logger.error(f"  -> Failed: {e}")
                results.append({
                    "pdf_path": str(pdf_path),
                    "pdf_title": pdf_path.stem,
                    "status": "FAILED",
                    "error": str(e)
                })
        
        # Save intermediate
        with open("step1_intermediate.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Step 1 completed. Saved to step1_intermediate.json")
        return results

    def run_step2_batch(self, step1_results: List[Dict]) -> List[Dict]:
        """Run Step 2 for all successful Step 1 items"""
        final_results = []
        to_process = [r for r in step1_results if r["status"] == "STEP1_DONE"]
        
        logger.info(f"\n--- STARTING STEP 2: EVENT EXTRACTION ({len(to_process)} files) ---")
        
        for item in to_process:
            pdf_path = Path(item["pdf_path"])
            logger.info(f"Step 2 Processing: {pdf_path.name}")
            
            try:
                images = self.extract_images_from_pdf(pdf_path)
                
                res = self.extract_events(images, item["categories"])
                
                # Merge results
                final_item = item.copy()
                final_item.update({
                    "events": res["events"],
                    "description": res["description"],
                    "step2_time": res["time_step2"],
                    "total_time": item["step1_time"] + res["time_step2"],
                    "status": "COMPLETED"
                })
                final_results.append(final_item)
                logger.info(f"  -> Found {len(res['events'])} events")
                
            except Exception as e:
                logger.error(f"  -> Failed Step 2: {e}")
                item["status"] = "STEP2_FAILED"
                item["error"] = str(e)
                final_results.append(item)
        
        # Add back failed items from Step 1
        failed_step1 = [r for r in step1_results if r["status"] == "FAILED"]
        final_results.extend(failed_step1)
        
        return final_results

    def process_hot_folder(self, output_json: str = "classification_results.json"):
        pdf_files = list(self.hot_folder.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDFs found.")
            return

        # Execute Queue
        step1_data = self.run_step1_batch(pdf_files)
        final_data = self.run_step2_batch(step1_data)   
        
        # Save Final
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(final_data, f, indent=2, ensure_ascii=False)
        logger.info(f"\nAll Done! Results saved to {output_json}")
        return final_data

def main():
    classifier = PDFClassifier(hot_folder="./samples")
    results = classifier.process_hot_folder(output_json="demo_qwen_results.json")
    
    # Print summary
    print("\n" + "="*60)
    print("CLASSIFICATION SUMMARY")
    print("="*60)
    for result in results:
        status_icon = "✓" if result["status"] == "COMPLETED" else "✗"
        cats = ", ".join(result.get('categories', ['N/A']))
        print(f"{status_icon} {result['pdf_title']}")
        print(f"  Categories: {cats}")
        print(f"  Desc: {result.get('description', 'N/A')}")
        
        events = result.get('events', [])
        if events:
            print(f"  Events ({len(events)}):")
            for evt in events:
                print(f"    - {evt.get('name', 'Unknown')} | {evt.get('date', 'N/A')} | {evt.get('time', 'N/A')}")
        else:
            print("  Events: None")
        print("-" * 40)
    print("="*60)

if __name__ == "__main__":
    main()
