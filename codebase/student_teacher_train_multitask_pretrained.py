"""Train federated multi-task models from optional teacher checkpoints."""

from config.config_stu_tea import get_config
from monai.utils import set_determinism
from monai.transforms import (
    AsDiscrete,
    EnsureChannelFirstd,
    Compose,
    LoadImaged,
    Orientationd,
    ResizeWithPadOrCropd,
    ScaleIntensityRangePercentilesd,
    Spacingd,
    RandFlipd,
    RandRotate90d,
    AsDiscreted,
)
from monai.data import Dataset, DataLoader
import monai
import torch
import wandb
import torch.nn as nn
import os
import glob
import shutil
import time
from networks.dynunet_multi_decoders import DynUNetMultiDecoder
from networks.dynunet_multi_decoders_bottleneck_features import (
    DynUNetMultiDecoderBTLFeat,
)
from networks.unet_multi_decoders import MHUNet_features
from networks.dynunet_multi_seg_heads_new import DynUNetMultiSegHead
from networks.basic_unet_multi_decoders import BasicUNetMultiDecoder
from utils import *
import argparse


def get_parser():
    """Build the command-line parser for a student-teacher experiment."""
    parser = argparse.ArgumentParser(description="Student-teacher training")
    parser.add_argument(
        "name",
        type=str,
        help="Experiment name.",
    )
    parser.add_argument(
        "-c",
        "--config_file",
        default=None,
        metavar="FILE",
        help="Path to an optional YAML configuration file.",
        type=str,
    )
    parser.add_argument(
        "-o",
        "--opts",
        help="Modify configuration options from the command line.",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def overwrite_protection(log_dir):
    """Confirm reuse of an existing writable experiment log directory."""
    if os.path.exists(log_dir):
        overwrite = "tmp"
        while overwrite not in ["y", "n"]:
            overwrite = input(
                f"{log_dir} already exists. Do you want to overwrite the "
                "experiment? [y|n]: "
            )
        if overwrite == "n":
            exit()
    else:
        os.makedirs(log_dir, exist_ok=True)
    if not os.access(log_dir, os.W_OK):
        print(f"Error: {log_dir} exists but is not writable.")
        exit()


if __name__ == "__main__":
    args = get_parser().parse_args()
    cfg = get_config(args)

    dataset_dir = cfg.DATA.TRAIN_DATA_PATH
    run_dir = cfg.DATA.WORK_DIR
    os.makedirs(run_dir, exist_ok=True)

    experiment_dir = os.path.join(run_dir, cfg.NAME)
    testset_dir = cfg.DATA.TEST_DATA_PATH

    pretrained_dir = cfg.DATA.PRETRAINED_DIR
    pretrained_use = cfg.DATA.PRETRAINED_USE

    total_round = cfg.TRAIN.TOTALROUND
    max_epochs = cfg.TRAIN.MAX_EPOCHS
    max_epochs_stu = cfg.TRAIN.MAX_EPOCHSSTU
    initial_lr = cfg.TRAIN.LR0
    final_lr = cfg.TRAIN.LREND
    fold = cfg.TRAIN.FOLD
    amp = cfg.TRAIN.AMP
    use_unlabeled_data = cfg.TRAIN.USEUNLABELED

    teacher_client_set = cfg.TEACLIENTS
    student_client_set = cfg.STUCLIENTS
    task_set = cfg.TASKS
    wandb_project_name = cfg.WANDBPROJ


    n_labeled_data = cfg.TRAIN.NLABELEDS
    n_unlabeled_data = cfg.TRAIN.NUNLABELEDS
    n_total_data = cfg.TRAIN.NTOTAL
    n_max_data = cfg.TRAIN.MAXDATA
    n_test_data = cfg.TRAIN.NTEST

    experiment_time_start = time.time()
    num_tasks = len(task_set)

    if use_unlabeled_data:
        n_total_data = [
            min(labeled + unlabeled, total)
            for labeled, unlabeled, total in zip(
                n_labeled_data,
                n_unlabeled_data,
                n_total_data,
            )
        ]
        n_total_data = [
            min(total, maximum)
            for total, maximum in zip(n_total_data, n_max_data)
        ]
        if not (
            len(teacher_client_set)
            == len(student_client_set)
            == len(task_set)
            == len(n_labeled_data)
            == len(n_total_data)
            == len(n_unlabeled_data)
        ):
            raise ValueError(
                "Client, task, and case-count collections must have equal lengths."
            )
    else:
        n_total_data = n_labeled_data
        n_total_data = [
            min(total, maximum)
            for total, maximum in zip(n_total_data, n_max_data)
        ]
        if not (
            len(teacher_client_set)
            == len(student_client_set)
            == len(task_set)
            == len(n_labeled_data)
        ):
            raise ValueError(
                "Client, task, and case-count collections must have equal lengths."
            )

    train_batch_size = cfg.TRAIN.BATCH_SIZETRA
    val_batch_size = cfg.TRAIN.BATCH_SIZEVAL
    stu_batch_size = cfg.TRAIN.BATCH_SIZESTU

    amp = cfg.TRAIN.AMP
    enable_teacher_amp = cfg.TRAIN.ENABLETEA
    enable_student_amp = cfg.TRAIN.ENABLESTU

    student_loss_function = cfg.TRAIN.LOSSSTU

    if cfg.TRAIN.FIX_RANDOM_SEED:
        set_determinism(seed=cfg.TRAIN.RANDOM_SEED)

    wandb_log_dir = os.path.join(experiment_dir, "logs")
    overwrite_protection(wandb_log_dir)
    parts = wandb_log_dir.split(os.sep)
    wandb_name = f"{parts[-3]}_{parts[-2]}"
    wandb.init(
        project=wandb_project_name,
        name=wandb_name,
        dir=wandb_log_dir,
    )

    with open(os.path.join(experiment_dir, "config.yaml"), "w+") as config_file:
        config_file.write(cfg.dump())

    if cfg.GPU:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = "cpu"

    print(f"Training on device: {device}")

    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=2)])
    post_label = Compose([AsDiscrete(to_onehot=2)])

    split_num = cfg.DATA.SPLIT_NUM
    val_interval = cfg.TRAIN.VAL_INTERVAL

    learning_rates_tea = [
        learning_rate_func(
            epoch,
            Emax=max_epochs * total_round,
            lr_0=initial_lr,
            lr_end=final_lr,
        )
        for epoch in range(max_epochs * total_round)
    ]
    lr_lists_tea = [
        learning_rates_tea[i : i + max_epochs]
        for i in range(0, len(learning_rates_tea), max_epochs)
    ]

    learning_rates_stu = [
        learning_rate_func(
            epoch,
            Emax=max_epochs_stu * total_round,
            lr_0=initial_lr,
            lr_end=final_lr,
        )
        for epoch in range(max_epochs_stu * total_round)
    ]
    lr_lists_stu = [
        learning_rates_stu[i : i + max_epochs_stu]
        for i in range(0, len(learning_rates_stu), max_epochs_stu)
    ]

    teacher_data_transforms = Compose(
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
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            AsDiscreted(keys=["label"], threshold_values=0.5),
        ]
    )

    teacher_data_transforms_val = Compose(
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

    print("Teacher transforms are defined!\n")

    student_img_only_transforms = Compose(
        [
            LoadImaged(keys=["image"], image_only=False),
            EnsureChannelFirstd(keys=["image"]),
            Spacingd(
                keys=["image"],
                pixdim=(1.5, 1.5, 3.0),
                mode=("bilinear"),
            ),
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRangePercentilesd(
                keys=["image"],
                lower=1,
                upper=99,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
            ResizeWithPadOrCropd(
                keys=["image"],
                spatial_size=(224, 224, 128),
                method="symmetric",
            ),
        ]
    )

    match cfg.NETWORK.NAME:
        case "DynUNetMultiDecoder":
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
                num_decoders=num_tasks,
            ).to(device)
            shared_layers = ["input_block", "downsamples", "bottleneck"]
            task_specific_layers = ["upsample_blocks", "output_blocks"]
        case "DynUNetMultiDecoderBTLFeat":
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
                num_decoders=num_tasks,
            ).to(device)
            shared_layers = ["input_block", "downsamples", "bottleneck"]
            task_specific_layers = ["upsample_blocks", "output_blocks"]
        case "DynUNetMultiSegHead":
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
                num_decoders=num_tasks,
            ).to(device)
            shared_layers = [
                "input_block",
                "downsamples",
                "bottleneck",
                "upsamples",
            ]
            task_specific_layers = ["feat_blocks", "output_blocks"]
        case "BasicUNetMultiDecoder":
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
            shared_layers = [
                "conv_0.conv_0.conv.weight",
                "conv_0.conv_0.conv.bias",
                "conv_0.conv_1.conv.weight",
                "conv_0.conv_1.conv.bias",
                "down_",
            ]
            task_specific_layers = ["upcat_", "final_conv"]
        case "MultiHeadUNet":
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
                num_decoders=num_tasks,
                feature_channels=8,
                channels=[8, 32, 64, 128, 256],
                strides=[2, 2, 2, 2],
                kernel_size=3,
                up_kernel_size=3,
                num_res_units=2,
                act="leakyrelu",
                norm="instance",
            ).to(device)
            shared_layers = []
            task_specific_layers = [
                f"UpHead{i}" for i in range(model_stu.num_decoders)
            ]

    for client in teacher_client_set:
        os.makedirs(os.path.join(experiment_dir, client), exist_ok=True)
        initial_final_pth_dir_teacher = os.path.join(
            experiment_dir,
            client,
            "teacher_model_state_dict.pth",
        )
        if pretrained_use:
            pretrained_pth_dir_teacher = os.path.join(
                pretrained_dir,
                f"local_fold{fold}",
                client,
                "teacher_model_state_dict.pth",
            )
            # The validated source checkpoint is copied unchanged; later resume code
            # expects it to use the project's wrapped checkpoint schema.
            try:
                loaded_checkpoint = torch.load(
                    pretrained_pth_dir_teacher,
                    map_location=device,
                )
                state_dict = (
                    loaded_checkpoint["model_state_dict"]
                    if "model_state_dict" in loaded_checkpoint
                    else loaded_checkpoint
                )
                model_tea.load_state_dict(state_dict, strict=True)
                shutil.copy(
                    pretrained_pth_dir_teacher,
                    initial_final_pth_dir_teacher,
                )
                print(
                    "Pre-trained parameters exactly match the teacher model."
                )
            except RuntimeError as error:
                raise RuntimeError(
                    "Pre-trained parameters do not match the teacher model:\n"
                    f"{error}"
                )
        else:
            generate_initial_pth_model_file(
                model_tea,
                initial_final_pth_dir_teacher,
            )

        wandb.define_metric(
            f"Teacher-Train/Loss-{client[7:]}",
            step_metric=f"{client[7:]}_epoch",
        )
        wandb.define_metric(
            f"Teacher-Val/Dice-{client[7:]}",
            step_metric=f"{client[7:]}_epoch",
        )
        wandb.define_metric(
            f"Teacher-Test/Dice-{client[7:]}",
            step_metric=f"{client[7:]}_epoch",
        )
        wandb.define_metric(
            f"LR/Teacher-{client[7:]}",
            step_metric=f"{client[7:]}_epoch",
        )

    for client_stu in student_client_set:
        os.makedirs(os.path.join(experiment_dir, client_stu), exist_ok=True)
        initial_final_pth_dir_student = os.path.join(
            experiment_dir,
            client_stu,
            "student_model_state_dict.pth",
        )
        generate_initial_pth_model_file(model_stu, initial_final_pth_dir_student)
        fl_final_pth_dir_student = os.path.join(
            experiment_dir,
            client_stu,
            "student_FL_model_state_dict.pth",
        )
        generate_initial_pth_model_file(model_stu, fl_final_pth_dir_student)

        wandb.define_metric(
            f"Student-Train/Total-Loss-{client_stu[7:]}",
            step_metric=f"{client_stu[7:]}_sepoch",
        )
        wandb.define_metric(
            f"Student-Val/Total-MSE-{client_stu[7:]}",
            step_metric=f"{client_stu[7:]}_sepoch",
        )
        wandb.define_metric(
            f"LR/Student-{client_stu[7:]}",
            step_metric=f"{client_stu[7:]}_sepoch",
        )
        for task in task_set:
            wandb.define_metric(
                f"Student-Per-Task/Train-Loss-Task-{task[:1].upper()}-"
                f"Client{client_stu[7:8]}",
                step_metric=f"{client_stu[7:]}_stepoch",
            )
            wandb.define_metric(
                f"Student-Per-Task/Val-MSE-Task-{task[:1].upper()}-"
                f"Client{client_stu[7:8]}",
                step_metric=f"{client_stu[7:]}_stepoch",
            )

    loss_function = monai.losses.DiceLoss(
        include_background=False,
        to_onehot_y=True,
        sigmoid=True,
        squared_pred=True,
    )
    dice_metric = monai.metrics.DiceMetric(
        include_background=False,
        reduction="mean",
        get_not_nans=True,
    )

    if student_loss_function == "MSE":
        loss_function_stu = nn.MSELoss(reduction="mean")
    elif student_loss_function == "L1":
        loss_function_stu = nn.L1Loss(reduction="mean")
    elif student_loss_function == "Cosine":
        loss_function_stu = CosineSimilarityLoss(reduction="mean")
    else:
        print("Unknown student loss function!")
    mse_metric_stu = monai.metrics.MSEMetric(
        reduction="mean",
        get_not_nans=True,
    )

    for current_round in range(total_round):
        start_time_round = time.time()
        print(f"\nRound {current_round + 1} started!")

        for client, task, n_case_tea in zip(
            teacher_client_set,
            task_set,
            n_labeled_data,
        ):
            # Build this teacher's training, validation, and test datasets.
            train_files, val_files = split_train_validation_fold(
                dataset_dir,
                client,
                n_case_tea,
                fold,
                split_num,
                seed=42,
            )

            test_images = sorted(
                glob.glob(os.path.join(testset_dir, "imagesTs", "*.nii.gz"))
            )[:n_test_data]
            test_labels = sorted(
                glob.glob(
                    os.path.join(testset_dir, f"labelsTs_{task}", "*.nii.gz")
                )
            )[:n_test_data]
            data_dicts_test = [
                {"image": image_name, "label": label_name}
                for image_name, label_name in zip(test_images, test_labels)
            ]
            print(
                f"Test set for {client} includes {len(data_dicts_test)} test cases!"
            )

            # Teacher training and validation loaders.
            train_ds = Dataset(data=train_files, transform=teacher_data_transforms)
            train_loader = DataLoader(
                train_ds,
                batch_size=train_batch_size,
                shuffle=True,
                num_workers=8,
            )
            val_ds = Dataset(data=val_files, transform=teacher_data_transforms_val)
            val_loader = DataLoader(
                val_ds,
                batch_size=val_batch_size,
                shuffle=True,
                num_workers=4,
            )

            test_ds = Dataset(
                data=data_dicts_test,
                transform=teacher_data_transforms_val,
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=val_batch_size,
                shuffle=True,
                num_workers=4,
            )

            # Restore the current teacher and prepare its optimizer and schedule.
            model = model_tea
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=1e-3,
                weight_decay=1e-5,
                amsgrad=True,
            )
            scaler = (
                torch.amp.GradScaler("cuda", enabled=enable_teacher_amp)
                if amp
                else None
            )
            scheduler = Custom_LR_Scheduler(optimizer, lr_lists_tea[current_round])

            initial_final_pth_dir_teacher = os.path.join(
                experiment_dir,
                client,
                "teacher_model_state_dict.pth",
            )
            model, _, optimizer = initialize_state_dict_model(
                initial_final_pth_dir_teacher,
                model,
                optimizer,
            )

            best_metric = -1
            best_metric_epoch = -1
            epoch_loss_values = []
            metric_values = []
            lr_list = []
            metric_values_test = []

            # Train the teacher locally for this communication round.
            start_time_teachers_epoch = time.time()
            for epoch in range(max_epochs):
                print("-" * 10)
                print(f"epoch {epoch + 1}/{max_epochs}")

                epoch_loss, step = teacher_train_batch_data(
                    train_ds,
                    train_loader,
                    device,
                    optimizer,
                    model,
                    loss_function,
                    scaler,
                    amp,
                    enable_teacher_amp,
                    client,
                )
                epoch_loss /= step
                wandb.log(
                    {
                        f"Teacher-Train/Loss-{client[7:]}": epoch_loss,
                        f"{client[7:]}_epoch": epoch + current_round * max_epochs,
                    }
                )

                epoch_loss_values.append(epoch_loss)
                print(
                    f"{client}: epoch {epoch + 1} average step loss = "
                    f"training loss: {epoch_loss:.4f}"
                )
                save_model_with_round(
                    model,
                    epoch,
                    current_round,
                    optimizer,
                    initial_final_pth_dir_teacher,
                )

                if (epoch + 1) % val_interval == 0:
                    metric = teacher_val_batch_data(
                        post_pred,
                        post_label,
                        val_loader,
                        device,
                        model,
                        dice_metric,
                        amp,
                        enable_teacher_amp,
                    )
                    wandb.log(
                        {
                            f"Teacher-Val/Dice-{client[7:]}": metric,
                            f"{client[7:]}_epoch": epoch
                            + current_round * max_epochs,
                        }
                    )
                    metric_values.append(metric)
                    if metric > best_metric:
                        best_metric = metric
                        best_metric_epoch = epoch + 1
                        model_best_dir_teacher = os.path.join(
                            experiment_dir,
                            client,
                            "teacher_model_best.pth",
                        )
                        save_model_with_round(
                            model,
                            epoch,
                            current_round,
                            optimizer,
                            model_best_dir_teacher,
                        )
                        print(f"\n{client}: best model saved.")
                    print(
                        f"{client}: current epoch: {epoch + 1}; current mean "
                        f"Dice: {metric:.4f}\n"
                        f"{client}: best mean Dice: {best_metric:.4f} at epoch "
                        f"{best_metric_epoch}"
                    )

                    metric_test = teacher_val_batch_data(
                        post_pred,
                        post_label,
                        test_loader,
                        device,
                        model,
                        dice_metric,
                        amp,
                        enable_teacher_amp,
                    )
                    print(
                        f"{client}: current epoch: {epoch + 1}; current test "
                        f"mean Dice: {metric_test:.4f}"
                    )
                    wandb.log(
                        {
                            f"Teacher-Test/Dice-{client[7:]}": metric_test,
                            f"{client[7:]}_epoch": epoch
                            + current_round * max_epochs,
                        }
                    )
                    metric_values_test.append(metric_test)

                lr_curr = scheduler.get_lr()
                wandb.log(
                    {
                        f"LR/Teacher-{client[7:]}": lr_curr[0],
                        f"{client[7:]}_epoch": epoch + current_round * max_epochs,
                    }
                )
                lr_list.append(lr_curr[0])
                scheduler.step()
            end_time_teachers_epoch = time.time()
            time_difference = end_time_teachers_epoch - start_time_teachers_epoch
            print(
                f"Teacher {client} training time:",
                round(time_difference / 60, 2),
                "minutes",
            )
            print(
                f"{client}: training completed; best metric: "
                f"{best_metric:.4f} at epoch {best_metric_epoch}"
            )

            save_teacher_data(
                epoch_loss_values,
                metric_values,
                metric_values_test,
                lr_list,
                max_epochs,
                os.path.join(experiment_dir, client),
                val_interval,
                client,
                current_round,
            )

            # Preserve the final-round teacher before replacing its shared encoder.
            if current_round == total_round - 1:
                model_last_round_dir = os.path.join(
                    experiment_dir,
                    client,
                    "teacher_last_round_model.pth",
                )
                save_model_with_round(
                    model,
                    epoch,
                    current_round,
                    optimizer,
                    model_last_round_dir,
                )
                print(f"Teacher {client} models from the last round are saved!\n")

        # Train each student from features produced by one teacher per task.
        for client_stu, n_case_tea, n_case_stu in zip(
            student_client_set,
            n_labeled_data,
            n_total_data,
        ):
            data_img_only_client = sorted(
                glob.glob(
                    os.path.join(dataset_dir, client_stu, "imagesTr", "*.nii.gz")
                )
            )[:n_case_stu]
            data_dicts_img_only_client = [
                {"image": image_name} for image_name in data_img_only_client
            ]

            train_ds_img_only_client = Dataset(
                data=data_dicts_img_only_client,
                transform=student_img_only_transforms,
            )
            train_loader_img_only_client = DataLoader(
                train_ds_img_only_client,
                batch_size=1,
                shuffle=True,
                num_workers=8,
            )

            for client, task in zip(teacher_client_set, task_set):
                features_writing_dir = os.path.join(
                    dataset_dir,
                    client_stu,
                    f"{task}_features_Tr",
                )
                initial_final_pth_dir_teacher = os.path.join(
                    experiment_dir,
                    client,
                    "teacher_model_state_dict.pth",
                )
                client_feature_generator(
                    features_writing_dir,
                    train_loader_img_only_client,
                    device,
                    model,
                    initial_final_pth_dir_teacher,
                )
                print(f"{client_stu}-{task} features are generated!")

            train_files, val_files = split_train_validation_stu_fold_new(
                dataset_dir,
                client_stu,
                n_case_tea,
                n_case_stu,
                task_set,
                fold,
                split_num,
                seed=42,
            )
            train_ds_stu = Dataset(
                data=train_files,
                transform=student_img_only_transforms,
            )
            train_loader_stu = DataLoader(
                train_ds_stu,
                batch_size=stu_batch_size,
                shuffle=True,
                num_workers=8,  # Use 4 workers with AMP if memory is constrained.
            )
            val_ds_stu = Dataset(
                data=val_files,
                transform=student_img_only_transforms,
            )
            val_loader_stu = DataLoader(
                val_ds_stu,
                batch_size=stu_batch_size,
                shuffle=True,
                num_workers=4,  # Use 2 workers with AMP if memory is constrained.
            )

            best_metric_stu = float("inf")
            best_metric_epoch_stu = float("inf")
            epoch_loss_values_stu = []
            metric_values_stu = []
            lr_list_stu = []

            epoch_loss_values_stu_tasks = {f"{task}": [] for task in task_set}
            metric_values_stu_tasks = {f"{task}": [] for task in task_set}

            # Optimize only the shared encoder while retaining task-specific heads.
            if cfg.NETWORK.NAME == "MultiHeadUNet":
                for key, param in model_stu.named_parameters():
                    if "UpHead" not in key:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
            else:
                for key, param in model_stu.named_parameters():
                    if any(key.startswith(layer) for layer in shared_layers):
                        param.requires_grad = True
                    else:
                        param.requires_grad = False

            optimizer_stu = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model_stu.parameters()),
                lr=1e-3,
                weight_decay=1e-5,
                amsgrad=True,
            )
            scaler_stu = (
                torch.amp.GradScaler("cuda", enabled=enable_student_amp)
                if amp
                else None
            )
            scheduler_stu = Custom_LR_Scheduler(
                optimizer_stu,
                lr_lists_stu[current_round],
            )

            initial_final_pth_dir_student = os.path.join(
                experiment_dir,
                client_stu,
                "student_model_state_dict.pth",
            )
            assign_teacher_decoders_to_student(
                experiment_dir,
                teacher_client_set,
                initial_final_pth_dir_student,
                task_set,
                shared_layers,
                task_specific_layers,
            )

            model_stu, _, optimizer_stu = initialize_state_dict_model(
                initial_final_pth_dir_student,
                model_stu,
                optimizer_stu,
            )

            for epoch in range(max_epochs_stu):
                start_time_students_epoch = time.time()
                print("-" * 10)
                print(f"epoch {epoch + 1}/{max_epochs_stu}")

                epoch_loss_stu, epoch_loss_tasks, step_stu = student_train_batch_data(
                    train_ds_stu,
                    train_loader_stu,
                    device,
                    optimizer_stu,
                    model_stu,
                    loss_function_stu,
                    scaler_stu,
                    amp,
                    enable_student_amp,
                    client_stu,
                    task_set,
                )
                epoch_loss_stu /= step_stu

                epoch_loss_values_stu.append(epoch_loss_stu)
                wandb.log(
                    {
                        f"Student-Train/Total-Loss-{client_stu[7:]}": (
                            epoch_loss_stu
                        ),
                        f"{client_stu[7:]}_sepoch": epoch
                        + current_round * max_epochs_stu,
                    }
                )

                for task in task_set:
                    epoch_loss_values_stu_tasks[f"{task}"].append(
                        epoch_loss_tasks[task] / step_stu
                    )
                    wandb.log(
                        {
                            f"Student-Per-Task/Train-Loss-Task-"
                            f"{task[:1].upper()}-Client{client_stu[7:8]}": (
                                epoch_loss_tasks[task] / step_stu
                            ),
                            f"{client_stu[7:]}_stepoch": epoch
                            + current_round * max_epochs_stu,
                        }
                    )

                print(
                    f"epoch {epoch + 1} average MSE step loss = MSE training "
                    f"loss: {epoch_loss_stu:.4f}"
                )
                save_model_with_round(
                    model_stu,
                    epoch,
                    current_round,
                    optimizer_stu,
                    initial_final_pth_dir_student,
                )

                if (epoch + 1) % val_interval == 0:
                    metric_stu, metric_tasks = student_val_batch_data(
                        val_loader_stu,
                        device,
                        model_stu,
                        mse_metric_stu,
                        amp,
                        enable_student_amp,
                        task_set,
                    )

                    metric_values_stu.append(metric_stu)
                    wandb.log(
                        {
                            f"Student-Val/Total-MSE-{client_stu[7:]}": metric_stu,
                            f"{client_stu[7:]}_sepoch": epoch
                            + current_round * max_epochs_stu,
                        }
                    )

                    for i, task in enumerate(task_set):
                        metric_values_stu_tasks[task].append(metric_tasks[task])
                        wandb.log(
                            {
                                f"Student-Per-Task/Val-MSE-Task-"
                                f"{task[:1].upper()}-Client{client_stu[7:8]}": (
                                    metric_tasks[task]
                                ),
                                f"{client_stu[7:]}_stepoch": epoch
                                + current_round * max_epochs_stu,
                            }
                        )

                    if metric_stu < best_metric_stu:
                        best_metric_stu = metric_stu
                        best_metric_epoch_stu = epoch + 1
                        model_best_dir_student = os.path.join(
                            experiment_dir,
                            client_stu,
                            "student_model_best.pth",
                        )
                        save_model_with_round(
                            model_stu,
                            epoch,
                            current_round,
                            optimizer_stu,
                            model_best_dir_student,
                        )
                        print(f"Student {client_stu}: best model saved")

                    print(
                        f"Student {client_stu}: current epoch: {epoch + 1}; "
                        f"current MSE metric: {metric_stu:.4f}\n"
                        f"Student {client_stu}: best MSE metric: "
                        f"{best_metric_stu:.4f} at epoch {best_metric_epoch_stu}"
                    )

                lr_curr_stu = scheduler_stu.get_lr()
                wandb.log(
                    {
                        f"LR/Student-{client_stu[7:]}": lr_curr_stu[0],
                        f"{client_stu[7:]}_sepoch": epoch
                        + current_round * max_epochs_stu,
                    }
                )
                lr_list_stu.append(lr_curr_stu[0])
                scheduler_stu.step()

                end_time_students_epoch = time.time()
                time_difference = end_time_students_epoch - start_time_students_epoch
                print(
                    f"Student {client_stu} training epoch {epoch + 1} time:",
                    round(time_difference / 60, 2),
                    "minutes",
                )
                print(
                    f"Student {client_stu} training status; best metric: "
                    f"{best_metric_stu:.4f} at epoch {best_metric_epoch_stu}"
                )

            save_student_data(
                epoch_loss_values_stu,
                epoch_loss_values_stu_tasks,
                metric_values_stu,
                metric_values_stu_tasks,
                lr_list_stu,
                max_epochs_stu,
                os.path.join(experiment_dir, client_stu),
                val_interval,
                client_stu,
                current_round,
                task_set,
            )

            for task in task_set:
                features_writing_dir = os.path.join(
                    dataset_dir,
                    client_stu,
                    f"{task}_features_Tr",
                )
                shutil.rmtree(features_writing_dir)

        # Federated averaging produces the shared student state for the next round.
        student_state_dirs = [
            os.path.join(
                experiment_dir,
                student_client_set[i],
                "student_model_state_dict.pth",
            )
            for i in range(len(student_client_set))
        ]
        student_fl_state_dict = FedAvg_student_parameters(
            student_state_dirs,
            n_total_data,
        )

        # Only the model parameters are federated; the checkpoint keeps the
        # optimizer state produced by the final local student update.
        for client_stu in student_client_set:
            initial_final_pth_dir_student = os.path.join(
                experiment_dir,
                client_stu,
                "student_model_state_dict.pth",
            )
            torch.save(
                {
                    "model_state_dict": student_fl_state_dict,
                    "epoch": epoch,
                    "current_round": current_round,
                    "optimizer_state_dict": optimizer_stu.state_dict(),
                },
                initial_final_pth_dir_student,
            )
            fl_final_pth_dir_student = os.path.join(
                experiment_dir,
                client_stu,
                "student_FL_model_state_dict.pth",
            )
            torch.save(
                {
                    "model_state_dict": student_fl_state_dict,
                    "epoch": epoch,
                    "current_round": current_round,
                    "optimizer_state_dict": optimizer_stu.state_dict(),
                },
                fl_final_pth_dir_student,
            )

        assign_student_FL_state_dict_to_teachers(
            experiment_dir,
            teacher_client_set,
            shared_layers,
            task_specific_layers,
        )
        print("Trained student parameters are assigned to teachers!")

        end_time_round = time.time()
        time_difference = end_time_round - start_time_round
        print(
            f"Round {current_round + 1} time:",
            round(time_difference / 60, 2),
            "minutes",
        )

    final_student_model_dir = os.path.join(
        experiment_dir,
        "final_student_model_state_dict.pth",
    )
    generate_initial_pth_model_file(model_stu, final_student_model_dir)

    assign_teacher_decoders_to_final_student(
        experiment_dir,
        teacher_client_set,
        final_student_model_dir,
        task_set,
        shared_layers,
        task_specific_layers,
    )

    if use_unlabeled_data:
        print("Multi-task training with labeled and unlabeled data is complete!")
    else:
        print("Multi-task training with labeled data is complete!")

    experiment_time_end = time.time()
    expe_difference = experiment_time_end - experiment_time_start
    print("Total experiment time:", round(expe_difference / 3600, 2), "hours")
