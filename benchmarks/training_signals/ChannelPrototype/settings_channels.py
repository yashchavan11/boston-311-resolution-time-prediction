"""Numerical commitments. Use no tuning or content source options."""
BASE_PROGRAM = "900153179c08de2d647e59215266fe4099df725a91cf3105a8f7af2152cccf52"
BASE_DESIGN = "14cc22799c0362d2e38ebcffdc16617735ffcc3b104d88f3eb5ca3e19499c244"
TEST = 2053
PILOT = (2111, 2113)
CONFIRM = tuple(range(2201,2225))
WORLDS = ("null","random","selected","presence","shift","outage")
ARMS = ("structured","availability","text","pixels","combined","style")
PRIMARY = (("selected","availability"),("selected","text"),("selected","pixels"),("shift","style"))
ALPHA = .05
ROUNDS = 60
MODEL = dict(objective="multiclass", num_class=3, learning_rate=.075,
             max_depth=4, num_leaves=12, min_data_in_leaf=48, lambda_l2=3.,
             max_bin=63, verbosity=-1, seed=71, deterministic=True,
             min_gain_to_split=.01, num_threads=1, force_col_wise=True)
VOCAB = dict(lowercase=True, analyzer="word", ngram_range=(1,2), sublinear_tf=True,
             norm="l2", min_df=8, max_features=256, strip_accents="unicode")
IMAGE_SIDE = 32
DUPLICATE_FRACTION = .18
OFFSET_DAYS = 21
