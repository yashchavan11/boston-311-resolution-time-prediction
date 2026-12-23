"""The pause on what residents wrote, as one switch that code obeys.

Since 23 December 2026 two things are on hold until permission is
clarified with the City (Yash's instruction of that day, decision RS23 in
docs/product/request_signals.md):

    no model is fitted on what residents wrote (descriptions, photographs)
    nothing more is read through Open311: the 14-day sample is all there is

A note in a document does not stop a script that someone runs from the
list of commands. This switch does. While it is on:

    the Open311 client refuses every call that would reach the network
    the field sample cannot be collected again and the intake watch cannot start
    the description pilot cannot run
    the prototype is built without the question that came from the pilot

What stays allowed: reading the tables the 14-day sample already produced
(counts, timings, which requests exist in which source), and every test,
because tests give the client a stand-in for the network and use invented
requests.

Lifting the pause is Yash's decision. It is one edit here and one in the
test that pins the switch, so that it cannot happen by accident.

A second switch, independent of the first
-----------------------------------------
The prototype once offered a question whose numbers came from the description
pilot. The pilot's results were withdrawn, and with them that question. It
stays off whatever happens to the pause: permission to work with descriptions
again would not bring it back. Reintroducing it is a separate research
decision (Yash's instruction of 23 December 2026), and it has its own switch
and its own pinned test.
"""

RESIDENT_CONTENT_PAUSED = True
PILOT_QUESTION_WITHDRAWN = True

NOTE = ("on hold since 23 December 2026, until permission for what residents wrote is clarified with the City. "
        "The switch is RESIDENT_CONTENT_PAUSED in benchmarks/request_signals/pause.py, and lifting it is Yash's decision")


class Paused(RuntimeError):
    """The work asked for is on hold. Nothing was read, fitted or sent."""


def paused() -> bool:
    return bool(RESIDENT_CONTENT_PAUSED)


def pilot_question_withdrawn() -> bool:
    """The prototype question that came from the description pilot is withdrawn. This does not follow the pause."""
    return bool(PILOT_QUESTION_WITHDRAWN)


def require_not_paused(what: str) -> None:
    """Stop here, before anything is read or sent, if the pause is on."""
    if paused():
        raise Paused(f"{what} is {NOTE}.")
