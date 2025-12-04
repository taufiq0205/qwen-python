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
        logger.info(f"Extracting images from {pdf_path.name}...")
        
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
        logger.info(f"Sampling {len(sampled_pages)} pages from {total_pages} total pages")
        
        for page_num in sampled_pages:
            page = doc[page_num]
            # Lower resolution for faster processing
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Resize to max 512px on longest side to reduce tokens
            img.thumbnail((1080, 1080), Image.Resampling.LANCZOS)
            images.append(img)
        
        doc.close()
        return images
    
    def classify_images(self, images: List[Image.Image]) -> Dict[str, any]:
        """Classify images using Qwen model"""
        logger.info(f"Classifying {len(images)} images...")
        
        # Updated Prompt for JSON Event Extraction
        prompt = """Analyze the provided content to extract distinct events and classify them.

1. extraction: Identify all events. For each event, extract the 'name', 'date', and 'time'. If specific date or time information is not present, use null.
2. classification: Determine exactly 3 primary categories that describe the overall collection of events. Ensure category names are distinct, single words, and highly relevant. Do not use 'other'.
3. secondary_classification: Generate 3 additional, distinct single-word categories not included in the primary set.
4. description: Write a brief 1-sentence description of the events.

Output the result strictly as a valid JSON object using the following schema:

{
  "events": [
    {
      "name": "string",
      "date": "string or null",
      "time": "string or null"
    }
  ],
  "categories": ["string", "string", "string"],
  "other_categories": ["string", "string", "string"],
  "description": "string"
}"""
        
        # Build messages with images (limit to 6 for speed)
        content = []
        for img in images[:6]:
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
                max_new_tokens=1024,  # INCREASED: JSON with events requires more tokens
                use_cache=True
            )
        
        generation_time = round(time.time() - start, 1)
        logger.info(f"Generation took: {generation_time}s")
        
        output_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        
        return self._parse_classification(output_text, generation_time)
    
    def _parse_classification(self, output_text: str, generation_time: float) -> Dict[str, any]:
        """Parse model output into structured format (JSON handling)"""
        
        # Locate the JSON content within the output (handles Markdown wrappers)
        try:
            # Find JSON between code blocks if present
            if "```json" in output_text:
                json_str = output_text.split("```json")[1].split("```")[0].strip()
            elif "```" in output_text:
                json_str = output_text.split("```")[1].split("```")[0].strip()
            else:
                # Attempt to find the first '{' and last '}'
                match = re.search(r'\{.*\}', output_text, re.DOTALL)
                if match:
                    json_str = match.group(0)
                else:
                    json_str = output_text

            data = json.loads(json_str)
            
            return {
                "events": data.get("events", []),
                "categories": data.get("categories", ["Uncategorized"]),
                "other_categories": data.get("other_categories", []),
                "description": data.get("description", "No description provided"),
                "raw_output": output_text,
                "generation_time": generation_time
            }

        except (json.JSONDecodeError, AttributeError) as e:
            logger.error(f"JSON Parsing failed: {e}. Output was: {output_text[:100]}...")
            return {
                "events": [],
                "categories": ["Error"],
                "other_categories": [],
                "description": "Failed to parse model output.",
                "raw_output": output_text,
                "generation_time": generation_time
            }
    
    def process_pdf(self, pdf_path: Path) -> Dict[str, any]:
        """Main processing pipeline for a single PDF"""
        start_time = time.time()
        result = {
            "pdf_title": pdf_path.stem,
            "pdf_path": str(pdf_path),
            "status": ProcessingStatus.PROCESSING.value,
            "timestamp": datetime.now().isoformat(),
            "events": [],
            "categories": None,
            "other_categories": None,
            "description": None,
            "error": None
        }
        
        try:
            logger.info(f"Processing PDF: {pdf_path.name}")
            
            # Extract images
            images = self.extract_images_from_pdf(pdf_path)
            
            if not images:
                raise ValueError("No images extracted from PDF")
            
            # Classify
            classification = self.classify_images(images)
            
            # Calculate total processing time
            total_time = round(time.time() - start_time, 1)
            
            # Update result with new fields
            result.update({
                "status": ProcessingStatus.COMPLETED.value,
                "events": classification["events"],
                "categories": classification["categories"],
                "other_categories": classification["other_categories"],
                "description": classification["description"],
                "generation_time": classification["generation_time"],
                "processing_time": total_time,
                "images_processed": len(images)
            })
            
            cats_str = ", ".join(classification['categories'])
            event_count = len(classification['events'])
            logger.info(f"✓ Completed: {pdf_path.name} -> {cats_str} | {event_count} events (took {total_time}s)")
            
        except Exception as e:
            logger.error(f"✗ Failed: {pdf_path.name} - {str(e)}")
            result.update({
                "status": ProcessingStatus.FAILED.value,
                "error": str(e),
                "processing_time": round(time.time() - start_time, 1)
            })
        
        return result
    
    def process_hot_folder(self, output_json: str = "classification_results.json") -> List[Dict[str, any]]:
        """Process all PDFs in hot folder"""
        pdf_files = list(self.hot_folder.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {self.hot_folder}")
            return []
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        results = []
        for pdf_path in pdf_files:
            result = self.process_pdf(pdf_path)
            results.append(result)
        
        # Save results to JSON
        output_path = Path(output_json)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_path}")
        return results


def main():
    # Initialize classifier
    classifier = PDFClassifier(
        model_id="Qwen/Qwen3-VL-2B-Instruct",
        hot_folder="./samples"
    )
    
    # Process all PDFs in hot folder
    results = classifier.process_hot_folder(output_json="classification_results.json")
    
    # Print summary
    print("\n" + "="*60)
    print("CLASSIFICATION SUMMARY")
    print("="*60)
    for result in results:
        status_icon = "✓" if result["status"] == "COMPLETED" else "✗"
        cats = ", ".join(result.get('categories', ['N/A']))
        event_count = len(result.get('events', []))
        print(f"{status_icon} {result['pdf_title']}: {cats} | {event_count} Events ({result['status']})")
    print("="*60)


if __name__ == "__main__":
    main()