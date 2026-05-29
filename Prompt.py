# Not training the Full model but only the LoRA part, which is much smaller and faster to train.
# https://arxiv.org/abs/2106.09685


from mlx_lm import generate, load
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.3")

# Make the initial prompt cache for the model
prompt_cache = make_prompt_cache(model)

# User turn
# prompt = "An object is placed 100 cm from a plane mirror. How far is the image from the object?"
prompt = """<s>[INST] The following are multiple choice questions about high school physics.

An object is placed 100 cm from a plane mirror. How far is the image from the object?

A. 200 cm
B. 100 cm
C. 50 cm
D. 300 cm

Answer:[/INST]"""
print("Prompt:", prompt)
messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(messages,add_generation_prompt=True)

# Assistant response
response = generate(model,tokenizer,prompt=prompt,verbose=True,prompt_cache=prompt_cache)

# # User turn
# prompt = "Explain the difference to DFPT."
# messages = [{"role": "user", "content": prompt}]
# prompt = tokenizer.apply_chat_template(messages,add_generation_prompt=True)

# # Assistant response
# response = generate(model,tokenizer,prompt=prompt,verbose=True,prompt_cache=prompt_cache)

# # Save the prompt cache to disk to reuse it at a later time
# save_prompt_cache("mistral_prompt.safetensors", prompt_cache)

# # Load the prompt cache from disk
# prompt_cache = load_prompt_cache("mistral_prompt.safetensors")