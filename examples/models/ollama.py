# 1. Install Ollama: https://github.com/ollama/ollama
# 2. Install the model you want to use: `ollama pull llama3.1:8b` (this has 4.9GB)
#
# `auto_launch=True` starts `ollama serve` for you if it isn't already running, and stops it
# again when this script exits. Leave it off (the default) if you manage the server yourself.


from browser_use import Agent, ChatOllama

llm = ChatOllama(model='llama3.1:8b', auto_launch=True)

Agent('find the founders of browser-use', llm=llm).run_sync()
