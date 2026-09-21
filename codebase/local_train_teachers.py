"""Train one local segmentation teacher for each configured client and task."""

from config.config_local import get_config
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
from monai.data import DataLoader, Dataset
import monai
import torch
import wandb
import os
import glob
import time
from monai.networks.nets import DynUNet, BasicUNet, UNet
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
    """Build the command-line parser for local teacher training."""
    parser = argparse.ArgumentParser(description="Local_train_teachers")
    parser.add_argument(
        "name",
        type=str,
        help="experiment name",
    )
    parser.add_argument(
        "-c",
        "--config_file",
        default=None,
        metavar="FILE",
        help="path to config file, ex new config from yml file",
        type=str,
    )
    parser.add_argument(
        "-o",
        "--opts",
        help="Modify config options using the command-line",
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
    max_epochs = cfg.TRAIN.MAX_EPOCHS
    initial_lr = cfg.TRAIN.LR0
    final_lr = cfg.TRAIN.LREND

    n_labeled_data = cfg.TRAIN.NLABELEDS
    n_max_data = cfg.TRAIN.MAXDATA
    n_labeled_data = [min(i, j) for i, j in zip(n_labeled_data, n_max_data)]

    n_test_data = cfg.TRAIN.NTEST
    train_batch_size = cfg.TRAIN.BATCH_SIZETRA
    val_batch_size = cfg.TRAIN.BATCH_SIZEVAL

    amp = cfg.TRAIN.AMP
    Enable_tea = cfg.TRAIN.ENABLETEA
    fold = cfg.TRAIN.FOLD

    Teacher_client_set = cfg.CLIENTS
    Task_set = cfg.TASKS
    wandb_project_name = cfg.WANDBPROJ

    if not (
        len(n_labeled_data) == len(Teacher_client_set) == len(Task_set)
    ):
        raise ValueError(
            "The client set length doesnt match the task and number of labeled cases set."
        )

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

    with open(os.path.join(experiment_dir, "config.yaml"), "w+") as f:
        f.write(cfg.dump())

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
            Emax=max_epochs,
            lr_0=initial_lr,
            lr_end=final_lr,
        )
        for epoch in range(max_epochs)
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

    print(f"Teacher transformation defined! \n")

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

    match cfg.NETWORK.NAME:
        case "BasicUNet":
            model_tea = BasicUNet(
                spatial_dims=3,
                in_channels=1,
                out_channels=2,
                features=(8, 32, 64, 128, 256, 8),
                norm="instance",
                act="LeakyReLU",
            ).to(device)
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
        case "DynUNet":
            model_tea = DynUNet(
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
            ).to(device)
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
        case "UNet":
            model_tea = UNet(
                spatial_dims=3,
                in_channels=1,
                out_channels=2,
                channels=[8, 32, 64, 128, 256],
                strides=[2, 2, 2, 2],
                kernel_size=3,
                up_kernel_size=3,
                num_res_units=2,
                act="leakyrelu",
                norm="instance",
            ).to(device)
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

    # Create one initial checkpoint per teacher when it does not already exist.
    for client in Teacher_client_set:
        os.makedirs(os.path.join(experiment_dir, client), exist_ok=True)
        initial_final_pth_dir_teacher = os.path.join(
            experiment_dir,
            client,
            f"teacher_model_state_dict.pth",
        )
        generate_initial_pth_model_file(model_tea, initial_final_pth_dir_teacher)

    # Train every configured client-task pair independently.
    client_idx = -1
    for client, test_label, num_cases in zip(
        Teacher_client_set,
        Task_set,
        n_labeled_data,
    ):
        start_time_teacher = time.time()
        print(f"\n Training teacher {client} started!")

        wandb.define_metric(
            f"image_grid_{client[7:]}",
            step_metric=f"{client[7:]}_index",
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

        initial_final_pth_dir_teacher = os.path.join(
            experiment_dir,
            client,
            f"teacher_model_state_dict.pth",
        )
        train_files, val_files = split_train_validation_fold(
            dataset_dir,
            client,
            num_cases,
            fold,
            split_num,
            seed=42,
        )

        test_images = sorted(
            glob.glob(os.path.join(testset_dir, "imagesTs", "*.nii.gz"))
        )[:n_test_data]
        test_labels = sorted(
            glob.glob(
                os.path.join(testset_dir, f"labelsTs_{test_label}", "*.nii.gz")
            )
        )[:n_test_data]
        data_dicts_test = [
            {"image": image_name, "label": label_name}
            for image_name, label_name in zip(test_images, test_labels)
        ]
        print(f"Testset for {client} includes {len(data_dicts_test)} test cases!")

        # Build client-specific training, validation, and test loaders.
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

        grid = make_image_grid_from_data_loader(train_loader)
        wandb.log(
            {
                f"image_grid_{client[7:]}": wandb.Image(grid),
                f"{client[7:]}_index": client_idx + 1,
            }
        )

        test_ds = Dataset(data=data_dicts_test, transform=teacher_data_transforms_val)
        test_loader = DataLoader(
            test_ds,
            batch_size=val_batch_size,
            shuffle=True,
            num_workers=4,
        )

        model = model_tea
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
            weight_decay=1e-5,
            amsgrad=True,
        )
        scaler = (
            torch.amp.GradScaler("cuda", enabled=Enable_tea) if amp else None
        )
        scheduler = Custom_LR_Scheduler(optimizer, learning_rates_tea)

        model, current_epoch, optimizer = initialize_state_dict_model(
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

        # Train and checkpoint the current teacher independently.
        for epoch in range(current_epoch, max_epochs):
            start_time_teachers_epoch = time.time()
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
                Enable_tea,
                client,
            )
            epoch_loss /= step
            wandb.log(
                {
                    f"Teacher-Train/Loss-{client[7:]}": epoch_loss,
                    f"{client[7:]}_epoch": epoch,
                }
            )

            epoch_loss_values.append(epoch_loss)
            print(
                f"{client}: epoch {epoch + 1} average step-loss = "
                f"train-loss: {epoch_loss:.4f}"
            )
            save_model(model, epoch, optimizer, initial_final_pth_dir_teacher)

            if (epoch + 1) % val_interval == 0:
                metric = teacher_val_batch_data(
                    post_pred,
                    post_label,
                    val_loader,
                    device,
                    model,
                    dice_metric,
                    amp,
                    Enable_tea,
                )
                wandb.log(
                    {
                        f"Teacher-Val/Dice-{client[7:]}": metric,
                        f"{client[7:]}_epoch": epoch,
                    }
                )
                metric_values.append(metric)
                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    model_best_dir_teacher = os.path.join(
                        experiment_dir,
                        client,
                        f"teacher_model_best.pth",
                    )
                    save_model(model, epoch, optimizer, model_best_dir_teacher)
                    print(f"\n {client}: model best is saved.")
                print(
                    f"{client}: current epoch: {epoch + 1} current mean dice: "
                    f"{metric:.4f} \n"
                    f"{client}: at epoch: {best_metric_epoch} best mean dice: "
                    f"{best_metric:.4f}"
                )

                metric_test = teacher_val_batch_data(
                    post_pred,
                    post_label,
                    test_loader,
                    device,
                    model,
                    dice_metric,
                    amp,
                    Enable_tea,
                )
                print(
                    f"{client}: current epoch: {epoch + 1} current test mean dice: "
                    f"{metric_test:.4f}"
                )
                wandb.log(
                    {
                        f"Teacher-Test/Dice-{client[7:]}": metric_test,
                        f"{client[7:]}_epoch": epoch,
                    }
                )
                metric_values_test.append(metric_test)

            lr_curr = scheduler.get_lr()
            wandb.log(
                {
                    f"LR/Teacher-{client[7:]}": lr_curr[0],
                    f"{client[7:]}_epoch": epoch,
                }
            )
            lr_list.append(lr_curr[0])
            scheduler.step()

            # Retain the existing zero-based midpoint checkpoint convention.
            if epoch == max_epochs // 2:
                mid_max_epoch_pth_dir_teacher = os.path.join(
                    experiment_dir,
                    client,
                    f"teacher_model_state_dict_E{max_epochs // 2}.pth",
                )
                save_model(model, epoch, optimizer, mid_max_epoch_pth_dir_teacher)

            # Refresh saved training plots every 20 epochs.
            if (epoch + 1) % 20 == 0:
                plot_teacher_data(
                    epoch_loss_values,
                    metric_values,
                    metric_values_test,
                    lr_list,
                    os.path.join(experiment_dir, client),
                    val_interval,
                    client,
                    epoch,
                )

            end_time_teachers_epoch = time.time()
            time_difference = end_time_teachers_epoch - start_time_teachers_epoch
            print(
                f"Teacher {client} epoch time taken:",
                round(time_difference / 60, 2),
                "minutes",
            )
        print(
            f"{client}: train completed, best_metric: {best_metric:.4f} "
            f"at epoch: {best_metric_epoch}"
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
            0,
        )

        end_time_teacher = time.time()
        time_difference = end_time_teacher - start_time_teacher
        print(
            f"{client} training time taken:",
            round(time_difference / 60, 2),
            "minutes",
        )

    print("Training local teachers is done!")
