# Load model directly
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from PIL import Image
import requests
import torch
import gc
import time
from io import BytesIO

# --- 1. Setup & Cleanup ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    device = "cuda"
    print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
else:
    print("⚠ No GPU detected")
    device = "cpu"

# --- 2. Load Processor & Model (BFloat16 - Like Code B) ---
print("Loading processor...")
model_id = "Qwen/Qwen3-VL-2B-Instruct" 
processor = AutoProcessor.from_pretrained(model_id)

# REMOVED: BitsAndBytesConfig (No more 4-bit quantization)
print(f"Loading model in BFloat16 (Native Precision)...")

model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16,  # <--- CHANGED: Matches Code B's precision
    attn_implementation="flash_attention_2",
)
print(f"✓ Model loaded successfully")

# --- 3. Image Processing (Must Resize to fit in VRAM) ---
image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"

print(f"Downloading image...")
response = requests.get(image_url)
image = Image.open(BytesIO(response.content))
original_size = image.size

# We retain the resize fix because BF16 uses more VRAM than 4-bit.
# Without this, the high-res image would definitely crash the 8GB card in BF16 mode.
image.thumbnail((512, 512), Image.Resampling.LANCZOS)
print(f"✓ Image resized: {original_size} -> {image.size}")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "What animal is on the candy?"}
        ]
    },
]

# --- 4. Inference ---
print("Processing inputs...")
inputs = processor.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

# Reset memory stats
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

print("Generating response...")
start_time = time.time()

with torch.inference_mode():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=128,
        do_sample=False, 
        use_cache=True
    )
end_time = time.time()

# --- 5. Metrics & Output ---
generation_time = end_time - start_time
new_tokens = len(outputs[0]) - inputs["input_ids"].shape[-1]
tokens_per_sec = new_tokens / generation_time

print(f"\n--- Performance Metrics ---")
print(f"Time taken: {generation_time:.2f} seconds")
print(f"Tokens per second: {tokens_per_sec:.2f} tokens/s")

if torch.cuda.is_available():
    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    print(f"GPU Memory (Peak): {peak_mem:.2f} GB")

print("\n--- Model Output ---")
print(processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
print("--- End Output ---")