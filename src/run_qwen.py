import torch
import time
import psutil
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# 1. Define the Model ID
model_id = "/mnt/c/Users/mtauf/.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203"

# 2. Load Model with Flash Attention 2 & bfloat16
#    attn_implementation="flash_attention_2" tells the model to use the library you just compiled.
#    torch_dtype=torch.bfloat16 is critical for RTX 4060 stability and speed.
print(f"Loading {model_id} with Flash Attention 2...")
start_load_time = time.time()
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto"
)
load_time = time.time() - start_load_time
print(f"Model loaded in {load_time:.2f} seconds")

# 3. Load Processor
processor = AutoProcessor.from_pretrained(model_id)

# 4. Prepare Input (Image + Text)
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# 5. Inference Preparation
#    Note: Ensure your transformers version supports image handling directly in apply_chat_template
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

# Move inputs to the same device as the model (CUDA)
inputs = inputs.to(model.device)

# Get initial metrics
print("\n" + "="*60)
print("INITIAL METRICS")
print("="*60)
process = psutil.Process()
initial_ram = process.memory_info().rss / 1024**3  # GB
print(f"RAM Usage: {initial_ram:.2f} GB")

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    initial_vram = torch.cuda.memory_allocated() / 1024**3  # GB
    print(f"GPU VRAM Allocated: {initial_vram:.2f} GB")
    print(f"GPU VRAM Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

# Token metrics
input_token_count = inputs.input_ids.shape[1]
print(f"Input Tokens: {input_token_count}")

# 6. Generate Output
print("\n" + "="*60)
print("GENERATING RESPONSE...")
print("="*60)
start_gen_time = time.time()
generated_ids = model.generate(**inputs, max_new_tokens=128)
generation_time = time.time() - start_gen_time

# 7. Decode Output
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)

# Calculate token metrics
output_token_count = len(generated_ids_trimmed[0])
total_tokens = input_token_count + output_token_count
tokens_per_second = output_token_count / generation_time if generation_time > 0 else 0

# Get final metrics
final_ram = process.memory_info().rss / 1024**3  # GB
ram_increase = final_ram - initial_ram

print("\n" + "="*60)
print("GENERATION METRICS")
print("="*60)
print(f"Generation Time: {generation_time:.2f} seconds")
print(f"Output Tokens: {output_token_count}")
print(f"Total Tokens (Input + Output): {total_tokens}")
print(f"Tokens/Second: {tokens_per_second:.2f}")

print("\n" + "="*60)
print("MEMORY METRICS")
print("="*60)
print(f"Final RAM Usage: {final_ram:.2f} GB")
print(f"RAM Increase: {ram_increase:.2f} GB")

if torch.cuda.is_available():
    final_vram = torch.cuda.memory_allocated() / 1024**3
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    reserved_vram = torch.cuda.memory_reserved() / 1024**3
    print(f"Final GPU VRAM Allocated: {final_vram:.2f} GB")
    print(f"Peak GPU VRAM Allocated: {peak_vram:.2f} GB")
    print(f"GPU VRAM Reserved: {reserved_vram:.2f} GB")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

print("\n" + "="*60)
print("OUTPUT")
print("="*60)
print(output_text[0