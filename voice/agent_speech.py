import re

from .turn import TextCommit, normalized

# Only these neutral phrases may be explicitly flushed at a tool boundary.
TRANSITIONS = frozenset({
    "我来算一下", "我来计算一下", "我先算一下", "我算一下", "让我算一下", "我来查一下",
    "我查一下", "我先查一下", "让我查一下", "请稍等", "稍等一下", "稍等我来算一下",
    "稍等我查一下", "我来核对一下",
})
RESULT_CLAIM = re.compile(
    r"已(?:经)?(?:为你|帮你|替你)?(?:完成|查到|查好|算出|算好|计算|查询|得到|处理好|办好|成功)|"
    r"(?:算|查|处理|办)(?:好|完)了|(?:计算|查询|任务|操作)(?:完|成功)|"
    r"(?:结果|答案|得数)(?:是|为|如下|[:：])|成功(?:了|完成)|"
    r"现在是\s*[\d零一二三四五六七八九十两]|[=＝]|"
    r"(?:等于|得|就是)\s*[\d零一二三四五六七八九十百千万两]|"
    r"^\s*[\d零一二三四五六七八九十百千万两]+[。！!\s]*$"
)


class AgentSpeech:
    """Keep speculative result claims away from playback until the round is resolved."""

    def __init__(self):
        self.buffer = TextCommit()
        self.held = []
        self.tool_ok = None

    def feed(self, text: str, *, low_buffer: bool):
        for part in self.buffer.feed(text, low_buffer=low_buffer):
            if self.held or (self.tool_ok is not True and RESULT_CLAIM.search(part)):
                self.held.append(part)
            else:
                yield part

    def tool_boundary(self):
        # An incomplete sentence must never be joined to a subsequent model round.
        pending = self.buffer.pending
        self.buffer = TextCommit()
        self.held.clear()
        if normalized(pending) in TRANSITIONS:
            yield pending

    def finish(self):
        tail = list(self.buffer.feed("", final=True))
        if self.tool_ok is False and (self.held or any(RESULT_CLAIM.search(part) for part in tail)):
            yield "这次工具调用没有成功，请稍后再试。"
            return
        yield from self.held
        yield from tail
