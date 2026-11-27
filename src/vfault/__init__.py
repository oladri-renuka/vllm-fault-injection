"""vfault: environmental fault injection and client-outcome classification for vLLM."""

__version__ = "0.1.0"

# The vLLM release every hook in plugin.py was checked against, line by line.
# runner.py refuses to start against any other installed version unless
# --allow-version-mismatch is passed, because the patched methods are internal API.
VLLM_PINNED = "0.33.0"
