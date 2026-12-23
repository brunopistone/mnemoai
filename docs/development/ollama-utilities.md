# Managing local Ollama models

Ollama manages the lifetime of models loaded on your machine. Run `ollama ps`
to see which models are loaded and when Ollama expects to unload them. To free
memory immediately, pass a model name from that list to `ollama stop`:

```bash
ollama ps
ollama stop qwen3.5:4b
```

To change the default idle period, set `OLLAMA_KEEP_ALIVE` in the environment
of the Ollama server and restart the server. For example, `10m` keeps a model
loaded for ten minutes after a request.

[Ollama server configuration](https://docs.ollama.com/faq) ·
[Configure MnemoAI's Ollama provider](../configuration/models.md#ollama-local)
