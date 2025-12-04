import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import time
from PIL import Image
import requests
from io import BytesIO

# 1. Load Image into Memory FIRST (Fixes the 3s lag)
print("Downloading image...")
image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
# Download and convert to PIL Object to stop re-downloading
response = requests.get(image_url)
image = Image.open(BytesIO(response.content))

# 2. Load Model
model_id = "Qwen/Qwen3-VL-2B-Instruct"
print(f"Loading {model_id}...")

# Optimization: Use bfloat16 and Flash Attention 2 (if installed)
# If Flash Attn 2 fails on Windows, remove attn_implementation="flash_attention_2"
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2", 
    device_map="auto",
)

# Optimization: Compile the model (One-time cost for faster subsequent runs)
# Note: On Windows, 'max-autotune' might be unstable. 'default' is safer.
try:
    print("Compiling model with torch.compile...")
    model = torch.compile(model) 
except Exception as e:
    print(f"Compilation skipped (Windows limitation): {e}")

processor = AutoProcessor.from_pretrained(model_id)

# 3. Prepare Inputs
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)

# 4. Generate
print("Generating...")
start = time.time()

with torch.inference_mode():
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=256,
        do_sample=False,       # Greedy decoding
        temperature=None,      # Disable temp for greedy
        top_p=None,            # Disable top_p for greedy
        use_cache=True
    )

print(f"Generation took: {time.time() - start:.2f}s")

# 5. Decode
output_text = processor.batch_decode(
    generated_ids, skip_special_tokens=True
)[0]
print(output_text)