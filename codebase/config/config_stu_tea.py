"""Default configuration for federated student-teacher training."""

from yacs.config import CfgNode as CN

_C = CN()

# Teacher clients, student clients, and tasks are positionally aligned.
_C.TEACLIENTS = ["Task03_Liver", "Task04_Kidney", "Task07_Pancreas", "Task09_Spleen"]
_C.STUCLIENTS = ["Task03_Liver", "Task04_Kidney", "Task07_Pancreas", "Task09_Spleen"]
_C.TASKS = ["liver", "kidney", "pancreas", "spleen"]
_C.WANDBPROJ = "student-teacher-ct-segmentation"

_C.TRAIN = CN()
_C.TRAIN.TOTALROUND = 10
_C.TRAIN.MAX_EPOCHS = 30  # Teacher epochs per communication round.
_C.TRAIN.MAX_EPOCHSSTU = 30  # Student epochs per communication round.
_C.TRAIN.LR0 = 2.5e-3
_C.TRAIN.LREND = 1e-5
_C.TRAIN.NLABELEDS = [50, 50, 50, 20]  # Requested labeled cases per client.
_C.TRAIN.NUNLABELEDS = [100, 100, 100, 100]  # Requested unlabeled cases per client.
_C.TRAIN.MAXDATA = [131, 210, 281, 41]
_C.TRAIN.NTOTAL = [131, 197, 281, 41]  # Per-client cap on selected training cases.
_C.TRAIN.NTEST = 50
_C.TRAIN.FOLD = 0
_C.TRAIN.AMP = True  # Enable the mixed-precision training path.
_C.TRAIN.USEUNLABELED = False  # Include unlabeled data in student training.
_C.TRAIN.ENABLETEA = True  # Enable teacher autocasting and gradient scaling.
_C.TRAIN.ENABLESTU = True  # Enable student autocasting and gradient scaling.
_C.TRAIN.VAL_INTERVAL = 2
_C.TRAIN.BATCH_SIZETRA = 4
_C.TRAIN.BATCH_SIZEVAL = 4
_C.TRAIN.BATCH_SIZESTU = 2
_C.TRAIN.LOSSSTU = "MSE"  # Supported values: MSE, L1, and Cosine.
_C.TRAIN.FIX_RANDOM_SEED = True
_C.TRAIN.RANDOM_SEED = 0


_C.NETWORK = CN()
# Supported by the student-teacher entry points: DynUNetMultiDecoder,
# DynUNetMultiDecoderBTLFeat, DynUNetMultiSegHead, BasicUNetMultiDecoder,
# and MultiHeadUNet.
_C.NETWORK.NAME = "DynUNetMultiDecoder"

_C.DATA = CN()
# These defaults target the project's container workspace layout.
_C.DATA.TRAIN_DATA_PATH = "/workspaces/Dataset"
_C.DATA.SPLITS_INFO_FILE = "splits.json"
_C.DATA.TEST_DATA_PATH = "/workspaces/Dataset/Testset_AMOS"
_C.DATA.WORK_DIR = "/workspaces/Runs"
_C.DATA.PRETRAINED_DIR = "/workspaces/Runs/DateTime/pretrained_teacher"
_C.DATA.PRETRAINED_USE = False
_C.DATA.SPLIT_NUM = 5

_C.GPU = True


def get_cfg_defaults():
    """Return an independent copy of the student-teacher defaults."""
    return _C.clone()


def get_config(args):
    """Apply CLI overrides, freeze, print, and return the run configuration."""
    cfg = get_cfg_defaults()
    cfg.NAME = args.name

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.freeze()
    print(cfg)
    return cfg
