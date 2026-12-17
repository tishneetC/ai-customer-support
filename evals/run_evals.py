import asyncio
from dataclasses import dataclass

from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from app.ai.decide import decide_async
from app.ai.schemas import Decision
from evals.golden_emails import GOLDEN_EMAILS

TRANSIENT_ERRORS = (
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)
MAX_RETRIES = 3


@dataclass
class SectionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.section == ctx.expected_output["section"]


@dataclass
class ActionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.action == ctx.expected_output["action"]


async def run_pipeline(email: str) -> Decision:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await decide_async(email)
        except TRANSIENT_ERRORS:
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(2 ** (attempt - 1))
    raise RuntimeError("Unreachable")


dataset = Dataset(
    name="golden-emails",
    cases=[
        Case(
            name=case["name"],
            inputs=case["email"],
            expected_output={"section": case["section"], "action": case["action"]},
        )
        for case in GOLDEN_EMAILS
    ],
    evaluators=[SectionMatches(), ActionMatches()],
)

if __name__ == "__main__":
    report = dataset.evaluate_sync(run_pipeline, max_concurrency=4)