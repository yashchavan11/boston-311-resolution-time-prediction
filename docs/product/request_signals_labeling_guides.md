# Labeling guides for descriptions (drafts that have never been applied)

**No label exists, and none may be made for now.** Nobody has labeled a single request with these guides. Work on what residents wrote is on hold until the City has answered about permission (`benchmarks/request_signals/pause.py`), and that includes labeling. The guides are kept so that the work can start correctly if it is allowed.

A keyword rule that fires on the words "bike lane" says the words are there. It does not say a car was in a bike lane. These guides are what a person would need to check that. Until a person has used them, nothing about what descriptions say is validated by human judgment.

**Who labels.** A person. Not a model of any kind: what a resident wrote may not be sent to a third-party AI, and a model's own labels cannot be the test of a model.

## 1. Rules for every service

1. **Label from the request as it stood at filing, and nothing else.** The labeler sees the redacted description. The labeling sheet must not show the status, the closure reason, the status note, how long the case took, the team, or any photo stamped more than two minutes after the request. A label written with the outcome in view is worthless as an input and worse as a test.
2. **Label what is stated, not what is likely.** "Car parked here all week" is "recurring: yes". "Car parked here" is "recurring: cannot tell".
3. **"Cannot tell" is always allowed** and is not a failure. A one-word description gets "cannot tell" in most fields.
4. **Record nothing that identifies anyone.** No plate, name, house number, face or business name goes into a label or a note. If the redaction missed one, the labeler flags the request and moves on.
5. **No overall severity score.** "How bad is it, 1 to 5" cannot be defined so that two people agree. The fields below are observable facts. Urgency is derived from them afterwards, if at all.
6. **A wrong service is a label.** A dead animal reported as litter is marked "belongs to another service", and its other fields are left empty.

## 2. Who is sampled, and how agreement is checked

- **Sample.** 200 app-filed requests per service, drawn the way the field sample was: by calendar day and a fixed seed, every request of the service on the drawn days until 200 are reached, with no regard to how any request ended.
- **Two labelers** label the same 200 independently.
- **Agreement** is measured per field with Cohen's kappa: the share of requests on which the two agree, corrected for the agreement two people would reach by chance. 1 is perfect agreement and 0 is chance. A field under 0.6 is rewritten or dropped. Disagreements are discussed, the guide is amended, and only then is a larger set labeled by one person.
- **Effort.** Five services, 200 requests, two labelers: 2,000 judgments of about 20 seconds, roughly 11 hours in total.

## 3. What the labels are for

1. To measure each keyword rule: of the requests a rule fires on, how many does a person give the same label (precision), and of the requests a person gives the label, how many does the rule find (recall).
2. To choose the options of an optional question. An option that people cannot tell apart in the text is unlikely to be answered reliably in a form.
3. Never as the thing a model is trained to predict in place of the outcome, and never to "validate" a model that produced them.

## 4. Illegal Parking

The City says its officers put safety violations first, naming blocked roadways, crosswalks, pedestrian ramps, bike lanes and fire hydrants, and that the vehicle is often gone before an officer arrives (boston.gov, parking enforcement page, read 23 December 2026). The fields follow that.

| Field | Values |
|---|---|
| What is blocked or violated (one) | bike lane · bus stop or bus lane · crosswalk · pedestrian ramp or accessible space · fire hydrant · driveway · sidewalk · travel lane (double parked) · resident-permit space · no-stopping, tow or loading zone · street-cleaning restriction · other · cannot tell |
| Is it there now | stated as there now · stated as recurring or long-standing · stated as already gone · cannot tell |
| Stated effect on access or safety | someone cannot pass (wheelchair, stroller, bus, emergency access) · view blocked · none stated |
| Kind of vehicle | commercial or delivery · private · cannot tell |
| How many vehicles | one · several · cannot tell |
| Stock text | the description is one of the app's preset phrases with nothing added · no |

If two things are blocked, take the first in this order: fire hydrant, pedestrian ramp or accessible space, crosswalk, bus stop or lane, bike lane, travel lane, sidewalk, driveway, the rest. The order is the City's stated priority as far as its page gives one, then by who is put at risk.

## 5. Litter & Debris

| Field | Values |
|---|---|
| What it is (one) | loose litter · bagged household trash · bulky item (furniture, mattress, appliance) · construction or yard debris · glass or other sharp objects · belongs to another service (dead animal, needles, overflowing public bin) · other · cannot tell |
| Where | street or gutter · sidewalk · park or other open space · private property or vacant lot · cannot tell |
| How much | a few items · a pile · spread along a block · cannot tell |
| Stated hazard | blocks the way · sharp or unsanitary · none stated |

"Where" matters most: in development data a litter request inside an open space went to a parks team 94 times in 100 and was closed within a day 56 times in 100, against 86 for the rest.

## 6. Sidewalk Repair

The City describes three responses: make safe, minor repair, and full restoration chosen by an engineering score (boston.gov, sidewalk repairs page). The labels describe the defect, and never guess the response.

| Field | Values |
|---|---|
| Defect (one) | raised or uneven slab · hole or missing section · crumbling surface · broken curb or ramp · loose brick or paver · utility cover or utility cut · other · cannot tell |
| Stated cause | tree root · construction or utility work · vehicle · weather · none stated |
| Stated consequence | someone fell or tripped · someone cannot pass · none stated |
| Extent | one spot · several slabs · most of a block · cannot tell |

## 7. Illegal Graffiti

The City says removal is first-come, first-served and limited to ground level, is done on private property only with the owner's written consent, is given priority when the graffiti is offensive, and is paused from mid-November to 1 April (boston.gov, graffiti removal page, read 23 December 2026).

| Field | Values |
|---|---|
| What it is on (one) | private building, door or fence · City building · sign, pole, signal or utility box · mailbox or other fixture that belongs to someone else · park structure or playground · bridge, underpass or highway wall · street or sidewalk surface · other · cannot tell |
| Height | reachable from the ground · higher · cannot tell |
| The reporter says it is offensive or hateful | yes · no. The labeler records that it is said, never the content |
| Size | a small tag · larger than a door · cannot tell |

"What it is on" decides the team. In development data Property Management closed 60% of its graffiti requests within 7 days, and the transportation teams that handle signs and signal boxes under 2%.

## 8. Illegally Blocked Sidewalk

Added because this is the service where the team that ends up with a request differs most (section 7 of the write-up), and what blocks the sidewalk is the obvious thing that could decide it.

| Field | Values |
|---|---|
| What blocks it (one) | parked vehicle · construction (fence, scaffolding, materials, dumpster) · trash or bulky items · plants · sign, pole or fixture · restaurant or shop furniture · other · cannot tell |
| Passable | fully blocked · narrowed · cannot tell |
| Stated as lasting | yes · no · cannot tell |

## 9. Photographs

No photograph was downloaded in this research, so there is no guide for them yet. If that phase is ever approved the rules are fixed in advance: only a photo stamped within two minutes of the request on a request that was open at the time; faces and plates blurred before a labeler sees it; the labels are the same observable fields as above (what the object is, what it is on, how much), and nothing about any person.
