"""Evaluate individual fold checkpoints on the configured segmentation test set.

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
from networks.dynunet_multi_seg_heads_new import DynUNetMultiSegHead
from networks.dynunet_multi_decoders_bottleneck_features import DynUNetMultiDecoderBTLFeat
from networks.unet_multi_decoders import MHUNet_features
from networks.basic_unet_multi_decoders import BasicUNetMultiDecoder
from monai.data import decollate_batch
from utils import *
import matplotlib.pyplot as plt

# Experiment and test-set paths are specific to the project container.
base_folder = "/workspaces/Runs/Scenario-Folder"

# Alternative AMOS test-set configuration:
# test_set_dir = "/workspaces/Dataset/Testset_AMOS"
# n_test_data = 276

test_set_dir = "/workspaces/Dataset/Testset_TotalSeg"
n_test_data = 626

folds = [0, 1, 2, 3, 4]

net_type = "DynUNetMultiDecoder"
# The path-routing block below currently handles the two student-teacher scenarios.
scenario_list = ["use_lbl_ulbl"]


local_models = ["teacher_model_state_dict.pth"]
lbl_ulbl_models = [
    "teacher_last_round_model.pth",
    "final_student_model_state_dict.pth",
]
just_lblb_models = [
    "teacher_last_round_model.pth",
    "final_student_model_state_dict.pth",
]

models_name_list = {}
for scenario in scenario_list:
    if scenario == "local":
        models_name_list["Locals"] = local_models
    if scenario == "just_lbl":
        models_name_list["StuTea_just_lbl"] = just_lblb_models
    if scenario == "use_lbl_ulbl":
        models_name_list["StuTea_lbl_ulbl"] = lbl_ulbl_models

student_teacher_model_base_dir = os.path.join(base_folder, f"{scenario_list[0]}_fold0")
client_list = sorted(
    [
        folder
        for folder in os.listdir(student_teacher_model_base_dir)
        if os.path.isdir(os.path.join(student_teacher_model_base_dir, folder))
        and folder != "logs"
    ]
)
# Tasks and clients are paired by position throughout evaluation.
# task_list = [task.split("_")[-1].lower() for task in client_list]
task_list = ["liver", "kidney", "pancreas", "spleen"]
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
        num_decoders=len(task_list),
        features=(8, 32, 64, 128, 256, 8),
        act="leakyrelu",
        norm="instance",
    ).to(device)

for fold_num in folds:
    print("==============================")
    print(f"The prediction results for Fold-{fold_num}")
    print("==============================")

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
        print(f"{client_list[task_idx]}: includes {len(data_dicts)} test cases!\n")

        for scenario in models_name_list:
            print(f"============ Results for {scenario} =============")
            for model_pth in models_name_list[scenario]:
                if scenario == "StuTea_just_lbl" and "final" not in model_pth:
                    student_teacher_model_base_dir = os.path.join(
                        base_folder,
                        f"just_lbl_fold{fold_num}",
                    )
                    model_dir = os.path.join(
                        student_teacher_model_base_dir,
                        client_list[task_idx],
                        model_pth,
                    )
                elif scenario == "StuTea_lbl_ulbl" and "final" not in model_pth:
                    student_teacher_model_base_dir = os.path.join(
                        base_folder,
                        f"use_lbl_ulbl_fold{fold_num}",
                    )
                    model_dir = os.path.join(
                        student_teacher_model_base_dir,
                        client_list[task_idx],
                        model_pth,
                    )
                elif scenario == "StuTea_just_lbl" and model_pth.startswith("final"):
                    student_teacher_model_base_dir = os.path.join(
                        base_folder,
                        f"just_lbl_fold{fold_num}",
                    )
                    model_dir = os.path.join(
                        student_teacher_model_base_dir,
                        model_pth,
                    )
                elif scenario == "StuTea_lbl_ulbl" and model_pth.startswith("final"):
                    student_teacher_model_base_dir = os.path.join(
                        base_folder,
                        f"use_lbl_ulbl_fold{fold_num}",
                    )
                    model_dir = os.path.join(
                        student_teacher_model_base_dir,
                        model_pth,
                    )
                else:
                    print("Scenario doesnt exist!")

                if "teacher" in model_pth:
                    model = model_tea
                elif "student" in model_pth:
                    model = model_stu
                else:
                    print("Model doesnt exists!")

                dict_load = torch.load(model_dir, weights_only=False)
                model.load_state_dict(dict_load["model_state_dict"])
                model.eval()
                with torch.no_grad():
                    for test_data in test_loader:
                        test_inputs, test_labels = (
                            test_data["image"].to(device),
                            test_data["label"].to(device),
                        )
                        if "student" in model_pth and len(task_list) > 1:
                            test_outputs = model(test_inputs)[task_idx]
                        else:
                            test_outputs = model(test_inputs)

                        test_outputs = [
                            post_pred(i) for i in decollate_batch(test_outputs)
                        ]
                        test_labels = [post_label(i) for i in decollate_batch(test_labels)]
                        case_dice = dice_metric(y_pred=test_outputs, y=test_labels)

                    metric = dice_metric.aggregate()[0].item()
                    dice_metric.reset()
                print(f"Dice metric: {scenario}-{model_pth} = {round(metric, 4)}")
            print("\n")

