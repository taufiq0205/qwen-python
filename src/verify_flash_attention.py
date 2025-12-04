import torch
import flash_attn
from flash_attn import flash_attn_func

try:
    # 1. Check CUDA availability
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not found. Check your NVIDIA drivers.")

    # 2. Verify Hardware Capability
    # RTX 4060 should return major=8, minor=9
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute Capability: {major}.{minor}")
    
    if major < 8:
        print("Warning: This GPU is too old for native bfloat16 support.")
    else:
        print("Hardware check: Ada Lovelace architecture detected. bfloat16 fully supported.")

    # 3. Run the Test in bfloat16
    print(f"\nTesting Flash Attention {flash_attn.__version__} with bfloat16...")
    
    # Create tensors with explicit bfloat16 dtype
    dtype = torch.bfloat16
    q = torch.randn(2, 8, 32, 64, device='cuda', dtype=dtype)
    k = torch.randn(2, 8, 32, 64, device='cuda', dtype=dtype)
    v = torch.randn(2, 8, 32, 64, device='cuda', dtype=dtype)

    # Run Flash Attention
    output = flash_attn_func(q, k, v)
    
    print("✅ Success! Flash Attention is working with bfloat16.")

except Exception as e:
    print(f"❌ Error: {e}")