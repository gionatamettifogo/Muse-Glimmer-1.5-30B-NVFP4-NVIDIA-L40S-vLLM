"""Build the optional image adapter for the pinned vLLM image and model file."""
from hashlib import sha256
from pathlib import Path

source = Path(".state/muse_glimmer.py").read_bytes()
if sha256(source).hexdigest() != "011a7fa301754b0cea34303bbaa6b7f8db51ff57fb0347f6845646f2f650d963":
    raise SystemExit("Unexpected Muse model file")
marker = "class MuseGlimmerProcessingInfo(BaseProcessingInfo):"
method = '''
    # Resolve the 1.5 vision defaults with this image's BaseProcessingInfo.
    # Same scopes and precedence as vllm 9a768a0 context.py.
    def _get_effective_mm_processor_kwargs(self, mm_kwargs):
        merged = self._merge_and_resolve_mm_processor_kwargs(mm_kwargs)
        processor = self.get_hf_processor()
        defaults = getattr(getattr(processor, "valid_processor_kwargs", None), "_defaults", {})
        for scope, proc in (("images_kwargs", processor.image_processor),
                            ("videos_kwargs", processor.video_processor)):
            values = {key: getattr(proc, key, None) for key in proc.valid_kwargs.__annotations__}
            values.update(getattr(processor, scope, {}))
            values.update(defaults.get(scope, {}))
            values.update(defaults.get("common_kwargs", {}))
            values.update(merged.get(scope, {}))
            merged[scope] = values
        return merged
'''
result = source.decode().replace(marker, marker + method).encode()
if sha256(result).hexdigest() != "22cb7ea1b37803ad826dcd9b9f00b3da3f140b696741e027aa3a4f292c6e706f":
    raise SystemExit("Unexpected vision adapter output")
Path(".state/muse_glimmer_vision.py").write_bytes(result)
