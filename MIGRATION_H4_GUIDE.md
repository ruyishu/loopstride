# LoopStride -> H4 (H200) Zero-to-Running Migration Guide

## 1. Directory Layout on H4
- **Code & Logs**: `/workspace/qr/zhangkun/loopstride`
- **Models, Checkpoints & Training Data**: `/workspace/fudan/zhangkun/loopstride`
- **Allowed GPUs**: Always check `nvidia-smi` first and explicitly export `CUDA_VISIBLE_DEVICES=4,5,6,7` (or a subset of idle cards in `4..7`).

## 2. Clone Code & Create Isolated Virtual Environments on H4
```bash
mkdir -p /workspace/qr/zhangkun /workspace/fudan/zhangkun/loopstride/{models,data,runs_v2,evals_v2}
cd /workspace/qr/zhangkun
git clone https://github.com/ruyishu/loopstride.git
cd loopstride

# Create training & evaluation venv (isolated inside /workspace/qr/zhangkun/envs, NEVER global pip!)
uv venv /workspace/qr/zhangkun/envs/loopstride --python 3.12
source /workspace/qr/zhangkun/envs/loopstride/bin/activate
uv pip install torch torchvision torchaudio vllm transformers accelerate datasets math-verify latex2sympy2_extended sentencepiece protobuf

# IMPORTANT: Install custom Ouro model support into vLLM!
VLLM_MODELS_DIR=$(python -c "import vllm, pathlib; print(pathlib.Path(vllm.__file__).parent / 'model_executor/models')")
cp env/vllm_ouro_patch/ouro.py "$VLLM_MODELS_DIR/ouro.py"
# Register "OuroForCausalLM": ("ouro", "OuroForCausalLM") in $VLLM_MODELS_DIR/registry.py (see env/vllm_ouro_patch/registry.py)
```

## 3. Download Official Base Models Directly on H4 (Fast Overseas Direct Link)
Do **NOT** transfer base models from old machines — H4 connects directly to HuggingFace at ~270ms:
```bash
hf download ByteDance/Ouro-1.4B-Thinking --local-dir /workspace/fudan/zhangkun/loopstride/models/Ouro-1.4B-Thinking
hf download ByteDance/Ouro-2.6B-Thinking --local-dir /workspace/fudan/zhangkun/loopstride/models/Ouro-2.6B-Thinking
hf download Qwen/Qwen3-1.7B              --local-dir /workspace/fudan/zhangkun/loopstride/models/Qwen3-1.7B
```

## 4. What Needs to Be Transferred from Old Cluster (`LA/LB/LC`)
1. **Evaluation benchmarks (`data/eval/*.jsonl`) & Stage-0 v5 probes**: **Already inside this GitHub repo!** (`0` transfer needed).
2. **Compiled training JSONLs (~230 MB total on `LA/LC` `/data/ibu-bi-ai-share-disk/zk/project/loopstride/data/`)**:
   - `compiled_v2_14b/*.jsonl`, `compiled_v2_26b/*.jsonl`
   - `v3_onpolicy_dpo.jsonl`, `v3_pure_sgpcot_r1_dpo.jsonl`, `v3_sgpcot_r1_dpo.jsonl`
   - `v5_loopdiff_off_dpo.jsonl`, `v5_sgp_delta1_off_dpo.jsonl`, `v5_loopdiff_direct_dpo.jsonl`, `v5_sgp_delta1_direct_dpo.jsonl`
   - **Fastest transfer (1 command via private HF dataset repo)**:
     ```bash
     # On LA/LC:
     unset HF_ENDPOINT
     HF_TOKEN=<YOUR_HF_WRITE_TOKEN> hf upload <your_hf_user>/loopstride-private-assets /data/ibu-bi-ai-share-disk/zk/project/loopstride/data data --repo-type dataset --private

     # On H4:
     HF_TOKEN=<YOUR_HF_READ_TOKEN> hf download <your_hf_user>/loopstride-private-assets --repo-type dataset --local-dir /workspace/fudan/zhangkun/loopstride
     ln -sfn /workspace/fudan/zhangkun/loopstride/data/compiled_v2_14b /workspace/qr/zhangkun/loopstride/data/compiled_v2_14b
     ln -sfn /workspace/fudan/zhangkun/loopstride/data/compiled_v2_26b /workspace/qr/zhangkun/loopstride/data/compiled_v2_26b
     ```
3. **Key Trained Checkpoints (Optional — only transfer final best checkpoints, skip `optimizer.pt`)**:
   - Best 2.6B: `runs_v2/loopstride_v2_26b`, `runs_v2/loopstride_ouro26b_matched`, `runs_v2/cleanfull_ouro26b_matched` (~5.2 GB each in bf16)
   - Best 1.4B: `runs_v2/loopstride_direct_14b`, `runs_v2/loopdiff_direct_14b`, `runs_v2/loopstride_v3_fixed_14b` (~2.8 GB each in bf16)
   - Upload with `--exclude "*optimizer*" --exclude "*scheduler*"` to `<your_hf_user>/loopstride-ckpts` (`--private`).
