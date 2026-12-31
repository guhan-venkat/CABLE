"""Stand-in for the cloud library the registered scripts import, so that they run unchanged on any machine: decorators return the function itself."""
class _Any:
    def __getattr__(self, n): return self
    def __call__(self, *a, **k): return self
class App:
    def __init__(self, *a, **k): pass
    def function(self, *a, **k): return lambda f: f
    def cls(self, *a, **k): return lambda f: f
    def local_entrypoint(self, *a, **k): return lambda f: f
Image = Volume = Secret = _Any()
