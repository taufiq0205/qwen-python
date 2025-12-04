import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import time
import psutil
import gc

# 1. Define the Model ID
model_id = "Qwen/Qwen3-VL-2B-Instruct"

# Helper function to print memory stats
def print_memory_stats(stage):
    if torch.cuda.is_available():
        print(f"\n[{stage}]")
        print(f"  GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    ram = psutil.virtual_memory()
    print(f"  RAM Used: {ram.used / 1024**3:.2f} GB / {ram.total / 1024**3:.2f} GB ({ram.percent}%)")

# Start timing
start_time = time.time()

# 2. Load Model with Flash Attention 2 & bfloat16
#    attn_implementation="flash_attention_2" tells the model to use the library you just compiled.
#    torch_dtype=torch.bfloat16 is critical for RTX 4060 stability and speed.
print(f"Loading {model_id} with Flash Attention 2...")
load_start = time.time()
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
    low_cpu_mem_usage=True  # Optimization: reduces RAM usage during loading
)
model.eval()  # Set to evaluation mode for inference
print(f"Model loaded in {time.time() - load_start:.2f}s")
print_memory_stats("After Model Load")

# 3. Load Processor
processor = AutoProcessor.from_pretrained(model_id)
print_memory_stats("After Processor Load")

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
prep_start = time.time()
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

# Move inputs to the same device as the model (CUDA)
inputs = inputs.to(model.device)
print(f"Input preparation took {time.time() - prep_start:.2f}s")
print_memory_stats("After Input Preparation")

# 6. Generate Output
print("Generating response...")
gen_start = time.time()

# Optimization: Use torch.inference_mode() for faster inference
with torch.inference_mode():
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=128,
        do_sample=False,  # Greedy decoding is faster than sampling
        num_beams=1,  # Beam search = 1 is fastest
        use_cache=True  # Enable KV cache for faster generation
    )

gen_time = time.time() - gen_start
print(f"Generation completed in {gen_time:.2f}s")
print_memory_stats("After Generation")

# 7. Decode Output
decode_start = time.time()
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True
)
decode_time = time.time() - decode_start

# 8. Performance Summary (calculate before printing output)
total_time = time.time() - start_time
model_load_time = load_start - start_time
prep_time = gen_start - prep_start
num_tokens = len(generated_ids_trimmed[0])
tokens_per_sec = num_tokens / gen_time if gen_time > 0 else 0

print("\n" + "="*60)
print("OUTPUT:")
print("="*60)
print(output_text[0])
print("="*60)

print("\n" + "="*60)
print("PERFORMANCE METRICS:")
print("="*60)
print(f"Total execution time: {total_time:.2f}s")
print(f"  - Model loading: {model_load_time:.2f}s")
print(f"  - Input preparation: {prep_time:.2f}s")
print(f"  - Generation: {gen_time:.2f}s")
print(f"  - Decoding: {decode_time:.2f}s")
print(f"\nGenerated tokens: {num_tokens}")
print(f"Tokens per second: {tokens_per_sec:.2f}")
print(f"Time per token: {gen_time / num_tokens * 1000:.2f}ms")
print_memory_stats("Final")
print("="*60)