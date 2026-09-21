"""Evaluate an ensemble of fold-specific teacher segmentation checkpoints.

This script is configured through the constants below and is intended to run in
the project's container environment, where the referenced data and checkpoint
paths are available.
"""

from monai.transforms import (
    AsDiscrete,
    EnsureChannelFirstd,
    Compose,
    LoadImaged,
    Orientationd,
    ResizeWithPadOrCropd,
    ScaleIntensityRangePercentilesd,
    Spacingd,
    AsDiscreted,
)
from monai.data import Dataset, DataLoader
import monai
import torch
import os
import glob
from networks.dynunet_multi_decoders import DynUNetMultiDecoder
from networks.dynunet_multi_decoders_bottleneck_features import DynUNetMultiDecoderBTLFeat
from networks.dynunet_multi_seg_heads_new import DynUNetMultiSegHead
from networks.unet_multi_decoders import MHUNet_features
from networks.basic_unet_multi_decoders import BasicUNetMultiDecoder
from utils import *
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Experiment and test-set paths are specific to the project container.
base_folder = "/workspaces/Runs/Scenario-Folder"

# Alternative AMOS test-set configuration:
# test_set_dir = "/workspaces/Dataset/Testset_AMOS"
# n_test_data = 276

test_set_dir = "/workspaces/Dataset/Testset_TotalSeg"
n_test_data = 626

net_type = "DynUNetMultiDecoder"
# Fold IDs are also used as list positions below, so they must remain contiguous
# and zero-based in the current workflow.
folds = [0, 1, 2, 3, 4]
# Available scenarios: "local", "just_lbl", and "use_lbl_ulbl".
scenario_list = ["use_lbl_ulbl"]

client_list = sorted(
    [
        folder
        for folder in os.listdir(
            os.path.join(base_folder, f"{scenario_list[0]}_fold0")
        )
        if os.path.isdir(
            os.path.join(
                os.path.join(base_folder, f"{scenario_list[0]}_fold0"),
                folder,
            )
        )
        and folder != "logs"
    ]
)
# Tasks and clients are paired by position throughout evaluation.
task_list = [task.split("_")[-1].lower() for task in client_list]
print("Client list:", client_list)
print("Task list:", task_list)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
data_transforms = Compose(
    [
        LoadImaged(keys=["image", "label"], image_only=False),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.5, 1.5, 3.0),
            mode=("bilinear", "nearest"),
        ),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        ScaleIntensityRangePercentilesd(
            keys=["image"],
            lower=1,
            upper=99,
            b_min=0.0,
            b_max=1.0,
            clip=False,
        ),
        ResizeWithPadOrCropd(
            keys=["image", "label"],
            spatial_size=(224, 224, 128),
            method="symmetric",
        ),
        AsDiscreted(keys=["label"], threshold_values=0.5),
    ]
)

post_pred = Compose([AsDiscrete(argmax=True, to_onehot=2)])
post_label = Compose([AsDiscrete(to_onehot=2)])
dice_metric = monai.metrics.DiceMetric(
    include_background=False,
    reduction="mean",
    get_not_nans=True,
)

# Teacher models use one decoder; student models use one decoder per task.
if net_type == "DynUNetMultiDecoder":
    model_tea = DynUNetMultiDecoder(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=1,
    ).to(device)
    model_stu = DynUNetMultiDecoder(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=len(task_list),
    ).to(device)
elif net_type == "DynUNetMultiDecoderBTLFeat":
    model_tea = DynUNetMultiDecoderBTLFeat(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=1,
    ).to(device)
    model_stu = DynUNetMultiDecoderBTLFeat(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=len(task_list),
    ).to(device)
elif net_type == "DynUNetMultiSegHead":
    model_tea = DynUNetMultiSegHead(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=1,
    ).to(device)
    model_stu = DynUNetMultiSegHead(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        filters=[8, 32, 64, 128, 256],
        norm_name="instance",
        act_name="leakyrelu",
        res_block=True,
        num_decoders=len(task_list),
    ).to(device)
elif net_type == "MHUNet_features":
    model_tea = MHUNet_features(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        num_decoders=1,
        feature_channels=8,
        channels=[8, 32, 64, 128, 256],
        strides=[2, 2, 2, 2],
        kernel_size=3,
        up_kernel_size=3,
        num_res_units=2,
        act="leakyrelu",
        norm="instance",
    ).to(device)
    model_stu = MHUNet_features(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        num_decoders=len(task_list),
        feature_channels=8,
        channels=[8, 32, 64, 128, 256],
        strides=[2, 2, 2, 2],
        kernel_size=3,
        up_kernel_size=3,
        num_res_units=2,
        act="leakyrelu",
        norm="instance",
    ).to(device)
elif net_type == "BasicUNetMultiDecoder":
    model_tea = BasicUNetMultiDecoder(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        num_decoders=1,
        features=(8, 32, 64, 128, 256, 8),
        act="leakyrelu",
        norm="instance",
    ).to(device)
    model_stu = BasicUNetMultiDecoder(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        num_decoders=4,
        features=(8, 32, 64, 128, 256, 8),
        act="leakyrelu",
        norm="instance",
    ).to(device)

for scenario in scenario_list:
    print(f"{scenario} ensembling is ongoing: \n")
    model_dir_base = [
        os.path.join(base_folder, f"{scenario}_fold{fold}") for fold in folds
    ]
    model = model_tea

    for task_idx, task in enumerate(task_list):
        test_images = sorted(
            glob.glob(os.path.join(test_set_dir, "imagesTs", "*.nii.gz"))
        )[:n_test_data]
        test_labels = sorted(
            glob.glob(os.path.join(test_set_dir, f"labelsTs_{task}", "*.nii.gz"))
        )[:n_test_data]
        data_dicts = [
            {"image": image_name, "label": label_name}
            for image_name, label_name in zip(test_images, test_labels)
        ]
        test_ds = Dataset(data=data_dicts, transform=data_transforms)
        test_loader = DataLoader(
            test_ds,
            batch_size=2,
            shuffle=True,
            num_workers=8,
        )
        model.eval()
        with torch.no_grad():
            for test_data in test_loader:
                test_inputs, test_labels = (
                    test_data["image"].to(device),
                    test_data["label"].to(device),
                )

                ens_test_outputs = None
                for fold in folds:
                    model_dir = os.path.join(
                        model_dir_base[fold],
                        client_list[task_idx],
                        "teacher_model_state_dict.pth",
                    )

                    dict_load = torch.load(model_dir, weights_only=False)
                    model.load_state_dict(dict_load["model_state_dict"])

                    test_outputs = model(test_inputs)
                    test_outputs = F.softmax(test_outputs, dim=1)
                    if ens_test_outputs is None:
                        ens_test_outputs = test_outputs / len(folds)
                    else:
                        ens_test_outputs += test_outputs / len(folds)

                ens_test_outputs = [
                    post_pred(i) for i in decollate_batch(ens_test_outputs)
                ]
                test_labels = [post_label(i) for i in decollate_batch(test_labels)]
                case_dice = dice_metric(y_pred=ens_test_outputs, y=test_labels)

            metric = dice_metric.aggregate()[0].item()
            dice_metric.reset()
        print(
            f"Dice metric Ens-{len(folds)} Folds for "
            f"{scenario}-{task}: {round(metric, 4)}"
        )

