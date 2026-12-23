export PATH=$HOME/.local/bin:$PATH
cd ~/ig; uv venv -p 3.12 .venv-train; . .venv-train/bin/activate
uv pip install torch torchvision 2>&1 | tail -2
uv pip install "axolotl" "flash-linear-attention==0.5.2" liger-kernel "huggingface_hub[hf_xet]" pyyaml 2>&1 | tail -5
uv pip uninstall causal-conv1d 2>&1 | tail -1
uv pip install "cut-cross-entropy[transformers] @ git+https://github.com/axolotl-ai-cloud/ml-cross-entropy.git" 2>&1 | tail -2
python -c "import axolotl, torch, fla; print(\"AXOLOTL\", axolotl.__version__, \"TORCH\", torch.__version__, \"FLA\", fla.__version__)"
echo TRAIN_SETUP_DONE
