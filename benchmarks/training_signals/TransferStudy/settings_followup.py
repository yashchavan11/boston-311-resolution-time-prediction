"""Preregistered controls for the missing-signal teaching experiment."""
PARENT_COMMITMENT = "14cc22799c0362d2e38ebcffdc16617735ffcc3b104d88f3eb5ca3e19499c244"
PARENT_PROGRAM = "900153179c08de2d647e59215266fe4099df725a91cf3105a8f7af2152cccf52"
TEST = 563
PILOT = (1133, 1139)
CONFIRM = tuple(range(1201,1249))
WORLDS = ("null", "random", "selected", "presence", "shift", "outage")
ARMS = ("hard", "self", "fallback", "availability", "content")
COMPARISONS = ("fallback", "availability", "self", "hard")
PRIMARY = "selected"
ERROR = .05
