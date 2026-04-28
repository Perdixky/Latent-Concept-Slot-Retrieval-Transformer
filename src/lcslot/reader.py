"""Reader boundary for connecting LCSlot retrieval to causal LMs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from lcslot.retrieval import GroupedContextBuilder, RetrievalGroup


@dataclass(frozen=True)
class ReaderRequest:
    question: str
    context: str | None = None
    retrieval_groups: list[RetrievalGroup] = field(default_factory=list)
    options: Mapping[str, str] | None = None
    system_prompt: str = (
        "Answer using only the provided context. For multiple-choice questions, "
        "return the single best option letter."
    )


@dataclass(frozen=True)
class ReaderResponse:
    text: str
    prompt: str
    model_id: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class PromptRenderer:
    def __init__(self, context_builder: GroupedContextBuilder | None = None) -> None:
        self.context_builder = context_builder or GroupedContextBuilder()

    def render(self, request: ReaderRequest) -> str:
        lines = [request.system_prompt.strip(), ""]
        if request.context:
            lines.extend(["Context:", request.context.strip(), ""])
        if request.retrieval_groups:
            lines.append("Retrieved LCSlot Context:")
            lines.append(self._render_groups(request.retrieval_groups))
            lines.append("")
        lines.extend(["Question:", request.question.strip()])
        if request.options:
            lines.append("")
            lines.append("Options:")
            for letter, value in sorted(request.options.items()):
                lines.append(f"{letter}. {value}")
        lines.append("")
        lines.append("Answer:")
        return "\n".join(lines)

    def _render_groups(self, groups: list[RetrievalGroup]) -> str:
        lines: list[str] = []
        for group in groups:
            lines.append(f"[retrieval_group slot={group.slot_id} relevance={group.relevance:.4f}]")
            for item in group.items:
                lines.append(
                    f"[chunk index={item.entry.index} time={item.entry.timestamp} "
                    f"score={item.score:.4f} query={item.query_index}] {item.entry.text}"
                )
        return "\n".join(lines)


class FakeReader:
    def __init__(
        self,
        answer: str | None = None,
        *,
        answer_by_prompt: Mapping[str, str] | None = None,
        default_answer: str = "A",
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.answer = answer
        self.answer_by_prompt = dict(answer_by_prompt or {})
        self.default_answer = default_answer
        self.renderer = renderer or PromptRenderer()

    def generate(self, request: ReaderRequest) -> ReaderResponse:
        prompt = self.renderer.render(request)
        text = self.answer if self.answer is not None else self._answer_for_prompt(prompt)
        return ReaderResponse(text=text, prompt=prompt, model_id="fake-reader")

    def _answer_for_prompt(self, prompt: str) -> str:
        for needle, answer in self.answer_by_prompt.items():
            if needle in prompt:
                return answer
        return self.default_answer


class HFLocalReader:
    """Local Hugging Face causal-LM reader.

    Transformers is imported lazily so tests can exercise the reader boundary
    without downloading model weights.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        *,
        device_map: str | None = "auto",
        torch_dtype: str = "auto",
        quantization: str | None = None,
        max_new_tokens: int = 64,
        trust_remote_code: bool = True,
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = trust_remote_code
        self.renderer = renderer or PromptRenderer()
        self._tokenizer = None
        self._model = None

    def generate(self, request: ReaderRequest) -> ReaderResponse:
        prompt = self.renderer.render(request)
        tokenizer, model = self._load()
        inputs = tokenizer(prompt, return_tensors="pt")
        if hasattr(model, "device"):
            inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        generated = outputs[0][inputs["input_ids"].shape[-1] :]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        return ReaderResponse(
            text=text,
            prompt=prompt,
            model_id=self.model_id,
            input_tokens=int(inputs["input_ids"].shape[-1]),
            output_tokens=int(generated.shape[-1]),
        )

    def _load(self):
        if self._tokenizer is not None and self._model is not None:
            return self._tokenizer, self._model

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
        kwargs = {"trust_remote_code": self.trust_remote_code, "torch_dtype": self.torch_dtype}
        if self.device_map is not None:
            kwargs["device_map"] = self.device_map
        if self.quantization is not None:
            from transformers import BitsAndBytesConfig

            if self.quantization == "4bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            elif self.quantization == "8bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()
        return self._tokenizer, self._model
