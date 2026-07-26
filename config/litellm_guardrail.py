"""Entry-point shim that LiteLLM's config loader can resolve.

LiteLLM resolves ``guardrail: <dotted.path>.<ClassName>`` by treating the dotted
path as a *file path relative to the directory holding config.yaml*, then
loading it with ``importlib.util.spec_from_file_location``. It never falls back
to a normal package import.

That has two consequences worth knowing before you go looking for the bug:

* the module file must physically sit next to (or under) the config directory;
* it is executed as a standalone module, so a package that uses relative
  imports has to be importable in its own right for those to resolve.

This one-line shim sidesteps both. It lives beside the config, has no relative
imports of its own, and pulls the real implementation from the installed
``deepeval_guardrail`` package (``pip install -e .`` from the repo root).
"""

from deepeval_guardrail.guardrail import DeepEvalFaithfulnessGuardrail

__all__ = ["DeepEvalFaithfulnessGuardrail"]
