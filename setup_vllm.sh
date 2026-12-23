export PATH=$HOME/.local/bin:$PATH
cd ~/ig; [ -d .venv-vllm ] || uv venv -p 3.12 .venv-vllm; . .venv-vllm/bin/activate
uv pip install vllm "huggingface_hub[hf_xet]" datasets sentence-transformers jsonschema pandas python-dotenv pydantic tqdm openai 2>&1 | tail -5
python -c "import vllm,torch;print(\"VLLM\",vllm.__version__,\"TORCH\",torch.__version__,torch.cuda.is_available())"
echo SETUP_DONE
