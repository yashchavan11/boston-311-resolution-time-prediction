"""Two locks on the commercial API path: nothing is spent without approval, and only invented text can be sent.

spending    Yash has API credits and has said that any actual spending needs his separate approval.
            ``SPENDING_APPROVED`` is False. With it False, the only client that can be used is the mock,
            which makes no call. Changing it is his decision, and a test pins it.

content     The brief rules out sending what residents wrote to any outside AI service. That is not a
            pause that lifts when the City answers: it is a rule of the project. So the functions here
            accept ``SyntheticText`` and nothing else. There is no function that wraps a real
            description for sending, and a plain string is refused. This stops an accident, such as
            passing a column of loaded text. It cannot stop someone who wraps real text by hand,
            which is why the rule is written down here as well.

            The same holds for pictures. ``SyntheticReport`` can carry a picture, and the only pictures
            this project has are ones a script draws. No photograph was downloaded in this research,
            and nothing here reads an image from a request.

Both locks apply to every provider. Yash has not said which provider his credits are with, and neither
provider may receive what a resident wrote or photographed without his separate, explicit approval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

SPENDING_APPROVED = False


class SpendingNotApproved(RuntimeError):
    """A paid API call was about to be made without Yash's approval."""


class NotSynthetic(TypeError):
    """Something other than an invented sentence was about to be sent to an outside service."""


@dataclass(frozen=True)
class SyntheticText:
    """A sentence made up for testing, with the kind of problem it was written to describe."""

    text: str
    kind: Optional[str] = None


@dataclass(frozen=True)
class SyntheticReport(SyntheticText):
    """An invented sentence that may come with a drawn picture (JPEG bytes). Either part can be empty, not both."""

    picture_jpeg: Optional[bytes] = None

    def __post_init__(self):
        if not self.text and not self.picture_jpeg:
            raise ValueError("an invented report needs a sentence, a drawn picture, or both")


def from_synthetic(pairs: Iterable) -> List[SyntheticText]:
    """Wrap the (sentence, kind) pairs that ``text_model.synthetic.sentences`` returns."""
    return [SyntheticText(str(text), kind) for text, kind in pairs]


def require_spending_approved(what: str) -> None:
    if not SPENDING_APPROVED:
        raise SpendingNotApproved(f"{what} would spend API credits. Spending needs Yash's separate approval "
                                  "(SPENDING_APPROVED in benchmarks/request_signals/api_labeling/guard.py). Use the mock client.")


def require_synthetic(items: Iterable) -> None:
    for item in items:
        if not isinstance(item, SyntheticText):
            raise NotSynthetic("only invented sentences (SyntheticText) may be sent to an outside service. "
                               "What residents wrote may not be, under the project's brief.")
