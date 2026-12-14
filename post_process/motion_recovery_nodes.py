"""Expose T8's motion decision in ComfyUI history, including abstention."""


class MotionRecoveryReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"did_repair": ("BOOLEAN",), "report": ("STRING",)}}

    RETURN_TYPES = ()
    FUNCTION = "report"
    OUTPUT_NODE = True
    CATEGORY = "VRGDG/MiniMax H3"

    def report(self, did_repair, report):
        return {"ui": {"did_repair": [bool(did_repair)], "report": [report]}}


NODE_CLASS_MAPPINGS = {"VRGDG_MotionRecoveryReport": MotionRecoveryReport}
