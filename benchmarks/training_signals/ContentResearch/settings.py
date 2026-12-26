"""Fixed settings. DESIGN.sha256 binds this file and the written protocol."""

PILOT = (101, 107)
CONFIRM = tuple(range(701, 725))
TEST_SEED = 47

WORLDS = ("null", "random", "selected", "presence", "shift", "outage")
HORIZONS = (1, 3, 7)
DAYS = 24 * 7
PER_DAY = 64
BLOCK = 14
FIRST_TEACHER = 8 * 7
FIRST_TEST = 16 * 7
MATURITY = 7
SLOTS = 288
LATE_FROM = 192
N_CELLS = 24

# Four pre-filing latent states, with independent access and extent conditional on context.
ACCESS_PRIOR = (.16, .12, .08, .10)        # constant, service, load, late
EXTENT_PRIOR = (.27, .08, .08, .06)        # constant, service, weekend, load
RANDOM_PRESENT = (.70, .55)
SELECTED_TEXT = (.30, .85)
SELECTED_IMAGE = (.20, .80)
LATE_PROB = .25
SEMANTIC = (.84, .82)
STYLE_SHIFT = (.89, .11)
ALIAS_RATE = .50
SIDE = 8
WIDTHS = (2, 4)
BACKGROUNDS = (30, 100)
CONTRAST = 100

# Survival is the reference class. All three intervals have a common risk set definition.
CLOSE_INTERCEPTS = (.10, -.15, -.40)
SERVICE_SPEED = (.90, 0., -.80)
CLOSE_CONTEXT = (-.40, -.50, -.35)         # late, weekend, load
CLOSE_HIDDEN = (-.55, -.65, -.18)         # signed access, extent, product
EXIT_INTERCEPTS = (-1.90, -2.20, -2.50)
EXIT_CONTEXT = (.10, .08)                  # service, late
EXIT_HIDDEN = (.38, -.18)                  # signed access, extent

RIDGE = 3.
SOFT_WEIGHT = .50
COUNT_LOOKBACK = 56
SERVICE_STRENGTH = 20.
SLOT_STRENGTH = 50.
BLEND_WEIGHT = .50
OPT = dict(maxiter=200, ftol=1e-12, gtol=1e-7, maxcor=15)

ARMS = ("count", "structure", "flags", "tokens", "pixels", "both",
        "shuffled", "student_structure", "student_both")
CONTRASTS = (
    ("structure", "count"), ("flags", "structure"), ("both", "flags"),
    ("both", "tokens"), ("both", "pixels"), ("both", "structure"),
    ("shuffled", "flags"), ("both", "shuffled"),
    ("student_structure", "structure"), ("student_both", "student_structure"),
    ("student_both", "structure"), ("student_both", "both"),
)
PRIMARY_WORLD = "selected"
PRIMARY = (("both", "flags"), ("student_both", "student_structure"), ("student_both", "structure"))
FAMILY_ERROR = .05
