import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
import time
from PIL import Image
import requests
from io import BytesIO

# 1. Load Image into Memory FIRST
print("Downloading image...")
image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
response = requests.get(image_url)
image = Image.open(BytesIO(response.content))

# 2. Hybrid Quantization Config
# LLM: 4-bit quantization for memory savings
# Vision: BF16 for quality preservation
print("Setting up hybrid quantization config...")
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,      # Compute in bf16
    bnb_4bit_use_double_quant=True,             # Extra compression
    bnb_4bit_quant_type="nf4",                  # NormalFloat4 quantization
    llm_int8_skip_modules=["visual"]            # Keep vision encoder in BF16
)

# 3. Load Model with Hybrid Quantization
model_id = "Qwen/Qwen3-VL-2B-Instruct"
print(f"Loading {model_id} with hybrid quantization...")
print("  - Vision Encoder: BF16 (full precision)")
print("  - LLM Decoder: 4-bit NF4 (quantized)")

try:
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        attn_implementation="flash_attention_2",
        device_map="auto",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    print("✓ Model loaded successfully with quantization!")
except Exception as e:
    print(f"✗ Error loading with quantization: {e}")
    print("\nFalling back to standard loading...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    )
    print("✓ Model loaded without quantization")

processor = AutoProcessor.from_pretrained(model_id)

# 4. Print Memory Usage
if torch.cuda.is_available():
    print(f"\nGPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

# 5. Prepare Inputs
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe this image in detail."},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)

# 6. Generate
print("\nGenerating...")
start = time.time()

with torch.inference_mode():
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=256,
        do_sample=False,
        temperature=None,
        top_p=None,
        use_cache=True
    )

generation_time = time.time() - start
print(f"Generation took: {generation_time:.2f}s")

# 7. Decode and Display
output_text = processor.batch_decode(
    generated_ids, skip_special_tokens=True
)[0]

print("\n" + "="*60)
print("OUTPUT:")
print("="*60)
print(output_text)
print("="*60)

# 8. Final Memory Stats
if torch.cuda.is_available():
    print(f"\nFinal GPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
