"""Shared checkpoint, training, plotting, and data-splitting utilities."""

import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.load.*weights_only=False.*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*TorchScript support for functional optimizers.*",
)

from monai.data import decollate_batch
from collections import OrderedDict
import torch
from tqdm import tqdm
import os
import shutil
import json
import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
from monai.data import MetaTensor, Dataset, DataLoader
import glob
import numpy as np
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import KFold
import torch.nn as nn
import time


# Checkpoint and tensor helpers

def generate_initial_pth_model_file(model, initial_pth_dir):
    """Create an initial model checkpoint unless the target already exists."""
    if not os.path.exists(initial_pth_dir):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": 0,
            },
            initial_pth_dir,
        )
        print(f"Initial model generated!")
    else:
        print(f"Initial model already exists!")


def initialize_state_dict_model(state_dict_dir, model, optimizer):
    """Restore model state and optional optimizer state from a project checkpoint."""
    dict_load = torch.load(state_dict_dir, weights_only=False)
    model.load_state_dict(dict_load["model_state_dict"])
    if "optimizer_state_dict" in dict_load:
        optimizer.load_state_dict(dict_load["optimizer_state_dict"])
    current_epoch = dict_load["epoch"]
    return model, current_epoch, optimizer


def z_normalize(input_tensor):
    """Normalize a tensor using its global mean and standard deviation."""
    mean = input_tensor.mean()
    std = input_tensor.std()
    epsilon = 1e-8
    return (input_tensor - mean) / (std + epsilon)


def batch_label_tensors(file_addresses, batch_size, device):
    """Load feature tensors and concatenate them along their first dimension."""
    tensor_list = []
    for i in range(min(batch_size, len(file_addresses))):
        loaded_tensor = torch.load(
            file_addresses[i], weights_only=False, map_location=device
        )
        tensor_list.append(loaded_tensor)

    concat_tensor = torch.cat(tensor_list, dim=0)
    return concat_tensor


def save_model(model, epoch, optimizer, path):
    """Save model, epoch, and optimizer state to a checkpoint."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def save_model_with_round(model, epoch, round, optimizer, path):
    """Save model state with epoch and communication-round metadata."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "current_round": round,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def batch_nifti_label_tensors(file_addresses, batch_size, device):
    """Load NIfTI arrays and concatenate them along their first dimension."""
    tensor_list = []
    for i in range(min(batch_size, len(file_addresses))):
        nifti_img = nib.load(file_addresses[i])
        nifti_data = nifti_img.get_fdata()
        loaded_tensor = MetaTensor(nifti_data).to(device)
        tensor_list.append(loaded_tensor)

    concat_tensor = torch.cat(tensor_list, dim=0)
    return concat_tensor


# Losses and learning-rate scheduling


def learning_rate_func(epoch, Emax, lr_0, lr_end):
    """Return the scheduled learning rate for a zero-based epoch."""
    Em = int(0.1 * Emax)
    if epoch < Em:
        return lr_0
    else:
        slope = (lr_end - lr_0) / (Emax - 1 - Em)
        return slope * (epoch - Em) + lr_0

class CosineSimilarityLoss(nn.Module):
    """Compute one minus cosine similarity for flattened batch items."""

    def __init__(self, reduction="mean", eps=1e-8):
        super(CosineSimilarityLoss, self).__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, x1, x2):
        """Compute cosine-similarity loss for two equally shaped tensors."""
        x1_flat = x1.view(x1.size(0), -1)
        x2_flat = x2.view(x2.size(0), -1)

        # The epsilon keeps zero-norm feature vectors numerically stable.
        x1_norm = x1_flat / (x1_flat.norm(dim=1, keepdim=True) + self.eps)
        x2_norm = x2_flat / (x2_flat.norm(dim=1, keepdim=True) + self.eps)

        cos_sim = (x1_norm * x2_norm).sum(dim=1)  # shape: (N,)
        loss = 1 - cos_sim  # shape: (N,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss  # No reduction.


class Custom_LR_Scheduler(torch.optim.lr_scheduler._LRScheduler):
    """Cycle through a caller-provided sequence of learning rates."""

    def __init__(self, optimizer, learning_rates):
        self.learning_rates = learning_rates
        super(Custom_LR_Scheduler, self).__init__(optimizer)

    def get_lr(self):
        """Return the learning rate selected for the scheduler's current epoch."""
        return [self.learning_rates[self.last_epoch % len(self.learning_rates)]]


# Teacher training and reporting


def teacher_train_batch_data(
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
):
    """Train a teacher for one loader pass and return summed loss and step count."""
    model.train()
    epoch_loss = 0
    step = 0
    for batch_data in train_loader:
        step += 1
        inputs, labels = (
            batch_data["image"].to(device),
            batch_data["label"].to(device),
        )
        optimizer.zero_grad()
        if amp and scaler is not None:
            with torch.amp.autocast("cuda", enabled=Enable_tea):
                outputs = model(inputs)
                loss = loss_function(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
        epoch_loss += loss.item()
        print(
            f"{client}: {step}/{len(train_ds) // train_loader.batch_size}, "
            f"step-loss: {loss.item():.4f}"
        )
    return epoch_loss, step


def teacher_val_batch_data(
    post_pred,
    post_label,
    val_loader,
    device,
    model,
    dice_metric,
    amp,
    Enable_tea,
):
    """Evaluate a teacher and return its aggregated Dice metric."""
    model.eval()
    with torch.no_grad():
        for val_data in val_loader:
            val_inputs, val_labels = (
                val_data["image"].to(device),
                val_data["label"].to(device),
            )
            if amp:
                with torch.amp.autocast("cuda", enabled=Enable_tea):
                    val_outputs = model(val_inputs)
            else:
                val_outputs = model(val_inputs)
            val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
            val_labels = [post_label(i) for i in decollate_batch(val_labels)]
            dice_metric(y_pred=val_outputs, y=val_labels)

        metric = dice_metric.aggregate()[0].item()
        dice_metric.reset()
    return metric


def save_teacher_data(
    epoch_loss_values,
    metric_values,
    metric_values_test,
    lr_list,
    max_epochs,
    run_folder_dir_t,
    val_interval,
    client,
    round,
):
    """Save teacher history as JSON and render a four-panel training plot."""
    saved_data = {
        "Loss_values_Dice": epoch_loss_values,
        "Metric_values_Val_Dice": metric_values,
        "Metric_values_test_Dice": metric_values_test,
        "List_of_used_lr": lr_list,
        "Max_Epoch": max_epochs,
    }
    with open(
        os.path.join(run_folder_dir_t, f"train_loss_and_metric_{round}_tea.json"),
        "w",
    ) as json_file:
        json.dump(saved_data, json_file, indent=4)

    train_jpeg_dir_t = os.path.join(
        run_folder_dir_t, f"tea_train_plot_{round}.jpg"
    )
    # Keep learning-rate, loss, validation, and test histories in separate panels.
    plt.figure(f"train {client}-R{round}", (12, 3))
    plt.subplot(1, 4, 1)
    plt.title("Learning Rate", fontsize=10)
    x = [i + 1 for i in range(len(lr_list))]
    y = lr_list
    plt.xlabel("epoch")
    plt.plot(x, y, label="LR", color="blue")
    plt.subplot(1, 4, 2)
    plt.title("Epoch Average Loss (Dice)", fontsize=10)
    x = [i + 1 for i in range(len(epoch_loss_values))]
    y = epoch_loss_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Loss", color="red")
    plt.subplot(1, 4, 3)
    plt.title(f"Val Mean Dice {client}", fontsize=10)
    x = [val_interval * (i + 1) for i in range(len(metric_values))]
    y = metric_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Val Dice", color="green")
    plt.subplot(1, 4, 4)
    plt.title(f"Test Mean Dice {client}", fontsize=10)
    x = [val_interval * (i + 1) for i in range(len(metric_values_test))]
    y = metric_values_test
    plt.xlabel("epoch")
    plt.plot(x, y, label="Test Dice", color="green")
    plt.savefig(train_jpeg_dir_t, format="jpeg")
    plt.clf()
    plt.close()


def plot_teacher_data(
    epoch_loss_values,
    metric_values,
    metric_values_test,
    lr_list,
    run_folder_dir_t,
    val_interval,
    client,
    epoch,
):
    """Refresh the temporary teacher-training plot for the current epoch."""
    train_jpeg_dir_t = os.path.join(
        run_folder_dir_t, f"temp_{client}_train_plot.jpg"
    )
    try:
        os.remove(train_jpeg_dir_t)
    except FileNotFoundError:
        pass

    # Keep learning-rate, loss, validation, and test histories in separate panels.
    plt.figure(f"train_{client}-E{epoch}", (12, 3))
    plt.subplot(1, 4, 1)
    plt.title("Learning Rate", fontsize=10)
    x = [i + 1 for i in range(len(lr_list))]
    y = lr_list
    plt.xlabel("epoch")
    plt.plot(x, y, label="LR", color="blue")
    plt.subplot(1, 4, 2)
    plt.title("Epoch Average Loss (Dice)", fontsize=10)
    x = [i + 1 for i in range(len(epoch_loss_values))]
    y = epoch_loss_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Loss", color="red")
    plt.legend()
    plt.subplot(1, 4, 3)
    plt.title(f"Val Mean Dice T{client[1:]}", fontsize=10)
    x = [val_interval * (i + 1) for i in range(len(metric_values))]
    y = metric_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Val Dice", color="green")
    plt.subplot(1, 4, 4)
    plt.title(f"Test Mean Dice T{client[1:]}", fontsize=10)
    x = [val_interval * (i + 1) for i in range(len(metric_values_test))]
    y = metric_values_test
    plt.xlabel("epoch")
    plt.plot(x, y, label="Test Dice", color="green")
    plt.legend()
    plt.savefig(train_jpeg_dir_t, format="jpeg")
    plt.clf()
    plt.close()


# Feature generation


def client_feature_generator(
    writing_directory,
    student_img_only_loader,
    device,
    teacher_model,
    FL_teacher_pth_dir,
):
    """Regenerate one client's teacher features in the requested directory.

    The destination is removed before writing. The loader is expected to yield one
    image at a time, and output names use the first five basename characters.
    """
    start_time = time.time()
    if os.path.exists(writing_directory):
        shutil.rmtree(writing_directory)
    os.makedirs(writing_directory, exist_ok=True)

    teacher_dict_load = torch.load(FL_teacher_pth_dir, weights_only=False)
    teacher_model.load_state_dict(teacher_dict_load["model_state_dict"])

    teacher_model.eval()
    with torch.no_grad():
        for img_data in tqdm(student_img_only_loader, desc="Processing image-features"):
            loaded_img = img_data["image"].to(device)
            _, feat_output = teacher_model(loaded_img, feature_out=True)

            file_path = img_data["image_meta_dict"]["filename_or_obj"][0]
            filename = os.path.splitext(os.path.basename(file_path))[0][0:5]
            student_features_dir = os.path.join(writing_directory, f"{filename}.pt")
            torch.save(feat_output.half(), student_features_dir)
    end_time = time.time()
    print(
        f"Time taken to generate features: "
        f"{round((end_time - start_time) / 60, 2)} minutes."
    )


def client_feature_generator_parallel(
    writing_directory,
    student_img_only_loader,
    device,
    teacher_model,
    FL_teacher_pth_dir,
):
    """Regenerate teacher features using a process pool for serialization.

    This variant follows the same destructive directory and filename contracts as
    :func:`client_feature_generator`.
    """
    start_time = time.time()
    if os.path.exists(writing_directory):
        shutil.rmtree(writing_directory)
    os.makedirs(writing_directory, exist_ok=True)

    teacher_dict_load = torch.load(FL_teacher_pth_dir, weights_only=False)
    teacher_model.load_state_dict(teacher_dict_load["model_state_dict"])

    teacher_model.eval()
    pool = Pool(processes=8)
    with torch.no_grad():
        for img_data in tqdm(student_img_only_loader, desc="Processing image-features"):
            loaded_img = img_data["image"].to(device)
            _, feat_output = teacher_model(loaded_img, feature_out=True)

            file_path = img_data["image_meta_dict"]["filename_or_obj"][0]
            filename = os.path.splitext(os.path.basename(file_path))[0][0:5]
            student_features_dir = os.path.join(writing_directory, f"{filename}.pt")
            pool.apply_async(torch.save, (feat_output.half().cpu(), student_features_dir))
        pool.close()
        pool.join()
    end_time = time.time()
    print(
        f"Time taken to generate features: "
        f"{round((end_time - start_time) / 60, 2)} minutes."
    )


def client_feature_generator_parallel_exe(
    writing_directory,
    student_img_only_loader,
    device,
    teacher_model,
    FL_teacher_pth_dir,
):
    """Regenerate teacher features using threads for serialization.

    This variant follows the same destructive directory and filename contracts as
    :func:`client_feature_generator`.
    """
    start_time = time.time()
    if os.path.exists(writing_directory):
        shutil.rmtree(writing_directory)
    os.makedirs(writing_directory, exist_ok=True)

    teacher_dict_load = torch.load(FL_teacher_pth_dir, weights_only=False)
    teacher_model.load_state_dict(teacher_dict_load["model_state_dict"])

    teacher_model.eval()
    with ThreadPoolExecutor(max_workers=8) as executor:
        with torch.no_grad():
            for img_data in tqdm(student_img_only_loader, desc="Processing image-features"):
                loaded_img = img_data["image"].to(device)
                _, feat_output = teacher_model(loaded_img, feature_out=True)

                file_path = img_data["image_meta_dict"]["filename_or_obj"][0]
                filename = os.path.splitext(os.path.basename(file_path))[0][0:5]
                student_features_path = os.path.join(
                    writing_directory, f"{filename}.pt"
                )
                executor.submit(
                    torch.save, feat_output.cpu().half(), student_features_path
                )

    end_time = time.time()
    print(
        f"Time taken to generate features: "
        f"{round((end_time - start_time) / 60, 2)} minutes."
    )


# Student training and reporting


def student_train_batch_data(
    train_ds,
    train_loader,
    device,
    optimizer,
    model,
    loss_function,
    scaler,
    amp,
    Enable_stu,
    client,
    task_set,
):
    """Train a student for one loader pass and return overall and task losses."""
    model.train()
    epoch_loss = 0
    mse_loss_tasks = {task: 0 for task in task_set}
    step = 0
    train_batch_size = train_loader.batch_size
    for batch_data in train_loader:
        step += 1
        inputs = batch_data["image"].to(device)
        optimizer.zero_grad()
        if amp and scaler is not None:
            with torch.amp.autocast("cuda", enabled=Enable_stu):
                _, all_features = model(inputs, feature_out=True)
                loss = 0
                for idx, task in enumerate(task_set):
                    labels_task = batch_label_tensors(
                        batch_data[f"label_{task[:4]}"], train_batch_size, device
                    )
                    if len(task_set) == 1:
                        loss_task = loss_function(
                            z_normalize(all_features), z_normalize(labels_task)
                        )
                    else:
                        loss_task = loss_function(
                            z_normalize(all_features[idx]), z_normalize(labels_task)
                        )
                    loss += loss_task / len(task_set)
                    mse_loss_tasks[task] += loss_task.item()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            _, all_features = model(inputs, feature_out=True)
            loss = 0
            for idx, task in enumerate(task_set):
                labels_task = batch_label_tensors(
                    batch_data[f"label_{task[:4]}"], train_batch_size, device
                )
                if len(task_set) == 1:
                    loss_task = loss_function(
                        z_normalize(all_features), z_normalize(labels_task)
                    )
                else:
                    loss_task = loss_function(
                        z_normalize(all_features[idx]), z_normalize(labels_task)
                    )
                loss += loss_task / len(task_set)
                mse_loss_tasks[task] += loss_task.item()
            loss.backward()
            optimizer.step()
        epoch_loss += loss.item()
        print(
            f"Student {client}: {step}/{len(train_ds) // train_loader.batch_size}, "
            f"step_loss: {loss.item():.4f}"
        )
    return epoch_loss, mse_loss_tasks, step


def student_val_batch_data(
    val_loader, device, model, mse_metric, amp, Enable_stu, task_set
):
    """Evaluate student feature replication and return overall and task metrics."""
    model.eval()
    val_batch_size = val_loader.batch_size
    sum_metrics_temp = 0
    sum_mse_tasks_temp = {task: 0 for task in task_set}
    metric_mse_tasks = {task: 0 for task in task_set}
    with torch.no_grad():
        for val_data in val_loader:
            val_inputs = val_data["image"].to(device)
            if amp:
                with torch.amp.autocast("cuda", enabled=Enable_stu):
                    _, val_features = model(val_inputs, feature_out=True)
            else:
                _, val_features = model(val_inputs, feature_out=True)

            for idx, task in enumerate(task_set):
                val_labels_task = batch_label_tensors(
                    val_data[f"label_{task[:4]}"], val_batch_size, device
                )
                if len(task_set) == 1:
                    mse_task = mse_metric(
                        y_pred=z_normalize(val_features),
                        y=z_normalize(val_labels_task),
                    )
                else:
                    mse_task = mse_metric(
                        y_pred=z_normalize(val_features[idx]),
                        y=z_normalize(val_labels_task),
                    )
                sum_metrics_temp += mse_task / len(task_set)
                sum_mse_tasks_temp[task] += mse_task
        metric = (sum(sum_metrics_temp) / (len(val_loader) * val_batch_size)).item()
        for task in task_set:
            metric_mse_tasks[task] = (
                sum(sum_mse_tasks_temp[task])
                / (len(val_loader) * val_batch_size)
            ).item()
        mse_metric.reset()
    return metric, metric_mse_tasks


def save_student_data(
    epoch_loss_values,
    epoch_loss_values_tasks,
    metric_values,
    metric_values_tasks,
    lr_list_stu,
    max_epochs,
    run_folder_student,
    val_interval,
    client,
    round,
    task_set,
):
    """Save student history as JSON and render its training summary plot."""
    saved_data = {
        "Loss_values_all": epoch_loss_values,
        "Metric_values_Val_all": metric_values,
        "List_of_used_lr": lr_list_stu,
        "Max_Epoch": max_epochs,
    }
    for task in task_set:
        saved_data[f"Loss_values_{task}"] = epoch_loss_values_tasks[task]
        saved_data[f"Metric_values_Val_{task}"] = metric_values_tasks[task]

    with open(
        os.path.join(run_folder_student, f"train_loss_and_metric_{round}_stu.json"),
        "w",
    ) as json_file:
        json.dump(saved_data, json_file, indent=4)

    curve_jpeg_dir = os.path.join(run_folder_student, f"stu_train_plot_{round}.jpg")
    # Display the learning rate, training losses, and validation metrics separately.
    plt.figure(f"train_{client}_r{round}", (9, 3))
    plt.subplot(1, 3, 1)
    plt.title("Learning Rate")
    x = [i + 1 for i in range(len(lr_list_stu))]
    y = lr_list_stu
    plt.xlabel("epoch")
    plt.plot(x, y)
    plt.subplot(1, 3, 2)
    plt.title("Epoch Average Loss")
    x = [i + 1 for i in range(len(epoch_loss_values))]
    y = epoch_loss_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Loss", color="black", marker=".", linestyle="-")
    for i, task in enumerate(task_set):
        y_temp = epoch_loss_values_tasks[task]
        plt.plot(x, y_temp, label=f"{task[:1]}-Loss")
    plt.legend()
    plt.subplot(1, 3, 3)
    plt.title("Val Metrics")
    x = [val_interval * (i + 1) for i in range(len(metric_values))]
    y = metric_values
    plt.xlabel("epoch")
    plt.plot(x, y, label="Metric", color="black", marker=".", linestyle="-")
    for i, task in enumerate(task_set):
        y_temp = metric_values_tasks[task]
        plt.plot(x, y_temp, label=f"{task[:1]}-Metric")
    plt.legend()
    plt.savefig(curve_jpeg_dir, format="jpeg")
    plt.clf()
    plt.close()


# Federated averaging and parameter transfer


def FedAvg_student_parameters(state_dict_dirs, n_list):
    """Return the sample-count-weighted average of student model states.

    ``n_list`` is positionally aligned with ``state_dict_dirs``.
    """
    state_dicts = [
        torch.load(sd, weights_only=False)["model_state_dict"]
        for sd in state_dict_dirs
    ]
    state_dict0 = state_dicts[0]
    n_tot = sum(n_list)
    average_dict = OrderedDict()

    for key in state_dict0.keys():
        average_value = sum(
            (n_list[i] / n_tot) * state_dicts[i][key]
            for i in range(len(state_dicts))
        )
        average_dict[key] = average_value

    print("Student FedAvg for the current round is done!")
    return average_dict


def assign_student_FL_state_dict_to_teachers(
    run_dir, client_list, shared_layers, task_specific_layers
):
    """Copy the federated student's shared encoder state into every teacher.

    The federated checkpoint is stored under the first client directory. Multi-head
    UNet checkpoints repeat shared encoder keys for each decoder, so one copy is used.
    """
    student_FL_model_dir = os.path.join(
        run_dir, client_list[0], f"student_FL_model_state_dict.pth"
    )
    stu_dict_load = torch.load(student_FL_model_dir, weights_only=False)

    HeadUNet_state = any(
        "UpHead0" in key for key in stu_dict_load["model_state_dict"]
    )
    if HeadUNet_state:
        encoder_keys_stu = [
            key
            for key in stu_dict_load["model_state_dict"]
            if not any(kw in key for kw in task_specific_layers)
        ]
        encoder_keys_stu = encoder_keys_stu[
            : (len(encoder_keys_stu) // len(task_specific_layers))
        ]
    else:
        encoder_keys_stu = [
            key
            for key in stu_dict_load["model_state_dict"]
            if any(layer in key for layer in shared_layers)
        ]

    for client in client_list:
        initial_final_pth_dir_teacher = os.path.join(
            run_dir, client, f"teacher_model_state_dict.pth"
        )
        tea_dict_load = torch.load(initial_final_pth_dir_teacher, weights_only=False)
        for key in encoder_keys_stu:
            tea_dict_load["model_state_dict"][key] = stu_dict_load[
                "model_state_dict"
            ][key]

        teacher_state_dict = tea_dict_load
        torch.save(teacher_state_dict, initial_final_pth_dir_teacher)


def assign_teacher_decoders_to_student(
    run_dir,
    client_list,
    initial_final_pth_dir_student,
    task_set,
    shared_layers,
    task_specific_layers,
):
    """Copy each task teacher's decoder state into the corresponding student head.

    ``task_set`` and ``client_list`` are positionally aligned, as are the filtered
    decoder-key lists from the teacher and student checkpoints.
    """
    student_dict_load = torch.load(initial_final_pth_dir_student, weights_only=False)
    for idx, task in enumerate(task_set):
        HeadUNet_state = any(
            "UpHead0" in key for key in student_dict_load["model_state_dict"]
        )
        if HeadUNet_state:
            task_decoder_keys = [
                key
                for key in student_dict_load["model_state_dict"]
                if f"UpHead{idx}" in key
            ]
        else:
            task_decoder_keys = [
                key
                for key in student_dict_load["model_state_dict"]
                if any(
                    f"{layer}.{idx}." in key for layer in task_specific_layers
                )
            ]

        initial_final_pth_dir_tea_task = os.path.join(
            run_dir, client_list[idx], f"teacher_model_state_dict.pth"
        )
        tea_dict_load_task = torch.load(
            initial_final_pth_dir_tea_task, weights_only=False
        )

        if HeadUNet_state:
            decoder_keys_tea = [
                key
                for key in tea_dict_load_task["model_state_dict"]
                if f"UpHead0" in key
            ]
        else:
            decoder_keys_tea = [
                key
                for key in tea_dict_load_task["model_state_dict"]
                if any(f"{layer}.0." in key for layer in task_specific_layers)
            ]

        # Key ordering maps the single teacher decoder to this student task head.
        for i, key in enumerate(decoder_keys_tea):
            student_dict_load["model_state_dict"][task_decoder_keys[i]] = (
                tea_dict_load_task["model_state_dict"][key]
            )

    torch.save(student_dict_load, initial_final_pth_dir_student)


def assign_teacher_decoders_to_final_student(
    run_dir,
    client_list,
    final_student_model_dir,
    task_set,
    shared_layers,
    task_specific_layers,
):
    """Assemble the final student from the federated encoder and teacher decoders.

    The federated checkpoint is stored under the first client directory. Tasks and
    clients, and the filtered teacher/student decoder keys, are positionally aligned.
    """
    student_FL_model_dir = os.path.join(
        run_dir, client_list[0], f"student_FL_model_state_dict.pth"
    )
    student_FL_dict_load = torch.load(student_FL_model_dir, weights_only=False)
    stu_final_dict_load = torch.load(final_student_model_dir, weights_only=False)

    HeadUNet_state = any(
        "UpHead0" in key for key in student_FL_dict_load["model_state_dict"]
    )
    if HeadUNet_state:
        encoder_keys_stu = [
            key
            for key in student_FL_dict_load["model_state_dict"]
            if not any(kw in key for kw in task_specific_layers)
        ]
    else:
        encoder_keys_stu = [
            key
            for key in student_FL_dict_load["model_state_dict"]
            if any(layer in key for layer in shared_layers)
        ]

    # Start with the shared encoder learned through student federated averaging.
    for key in encoder_keys_stu:
        stu_final_dict_load["model_state_dict"][key] = student_FL_dict_load[
            "model_state_dict"
        ][key]

    for idx, task in enumerate(task_set):
        if HeadUNet_state:
            task_decoder_keys_stu = [
                key
                for key in stu_final_dict_load["model_state_dict"]
                if f"UpHead{idx}" in key
            ]
        else:
            task_decoder_keys_stu = [
                key
                for key in stu_final_dict_load["model_state_dict"]
                if any(
                    f"{layer}.{idx}." in key for layer in task_specific_layers
                )
            ]

        initial_final_pth_dir_tea = os.path.join(
            run_dir, client_list[idx], f"teacher_model_state_dict.pth"
        )
        task_tea_dict_load = torch.load(
            initial_final_pth_dir_tea, weights_only=False
        )

        if HeadUNet_state:
            decoder_keys_tea = [
                key
                for key in task_tea_dict_load["model_state_dict"]
                if f"UpHead0" in key
            ]
        else:
            decoder_keys_tea = [
                key
                for key in task_tea_dict_load["model_state_dict"]
                if any(f"{layer}.0." in key for layer in task_specific_layers)
            ]

        # Key ordering maps the single teacher decoder to this student task head.
        for i, key in enumerate(decoder_keys_tea):
            stu_final_dict_load["model_state_dict"][task_decoder_keys_stu[i]] = (
                task_tea_dict_load["model_state_dict"][key]
            )

    torch.save(stu_final_dict_load, final_student_model_dir)


# Dataset splitting and visualization


def get_fold(data_dicts, fold_idx, n_splits=5, seed=42):
    """Return one deterministic shuffled K-fold train/validation split."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    all_splits = list(kf.split(data_dicts))
    train_indices, val_indices = all_splits[fold_idx]
    train_data = [data_dicts[i] for i in train_indices]
    val_data = [data_dicts[i] for i in val_indices]
    return train_data, val_data


def split_train_validation_fold(
    dataset_dir, client, num_cases, fold_idx=0, n_splits=5, seed=42
):
    """Build and split a teacher dataset from independently sorted image/label paths."""
    data_dir_teacher = os.path.join(dataset_dir, client)
    train_images = sorted(
        glob.glob(os.path.join(data_dir_teacher, "imagesTr", "*.nii.gz"))
    )[:num_cases]
    train_labels = sorted(
        glob.glob(os.path.join(data_dir_teacher, "labelsTr", "*.nii.gz"))
    )[:num_cases]
    # Sorting is the existing contract for positionally pairing images and labels.
    data_dicts = [
        {"image": image_name, "label": label_name}
        for image_name, label_name in zip(train_images, train_labels)
    ]
    train_files, val_files = get_fold(data_dicts, fold_idx, n_splits, seed)
    print(
        f"\n Dataset Teacher {client} for fold-{fold_idx} includes "
        f"{len(train_files)} training cases and {len(val_files)} validation cases!"
    )

    return train_files, val_files


def split_train_validation_stu_fold(
    dataset_dir,
    client_stu,
    n_case_stu,
    task_set,
    fold_idx=0,
    n_splits=5,
    seed=42,
):
    """Build and split a student dataset from sorted images and task features."""
    data_dir_client = os.path.join(dataset_dir, client_stu)
    train_images = sorted(
        glob.glob(os.path.join(data_dir_client, "imagesTr", "*.nii.gz"))
    )[:n_case_stu]
    train_labels = {
        task: sorted(
            glob.glob(
                os.path.join(data_dir_client, f"{task}_features_Tr", "*.pt")
            )
        )
        for task in task_set
    }
    # Image and feature lists are positionally aligned after sorting.
    data_dicts = [
        {
            "image": image_name,
            **{
                f"label_{task[:4]}": train_labels[task][i]
                for task in task_set
            },
        }
        for i, image_name in enumerate(train_images)
    ]
    train_files, val_files = get_fold(data_dicts, fold_idx, n_splits, seed)
    print(
        f"\n Student {client_stu} for fold-{fold_idx} includes "
        f"{len(train_files)} training cases and {len(val_files)} validation cases! \n"
    )

    return train_files, val_files


def split_train_validation_stu_fold_new(
    dataset_dir,
    client_stu,
    num_cases,
    n_case_stu,
    task_set,
    fold_idx=0,
    n_splits=5,
    seed=42,
):
    """Split labeled student cases, then append unlabeled cases to training."""
    data_dir_client = os.path.join(dataset_dir, client_stu)

    train_images_all = sorted(
        glob.glob(os.path.join(data_dir_client, "imagesTr", "*.nii.gz"))
    )[:n_case_stu]
    train_labels_all = {
        task: sorted(
            glob.glob(
                os.path.join(data_dir_client, f"{task}_features_Tr", "*.pt")
            )
        )
        for task in task_set
    }

    train_images_labled = sorted(
        glob.glob(os.path.join(data_dir_client, "imagesTr", "*.nii.gz"))
    )[:num_cases]
    train_labels_labled = {
        task: train_labels_all[task][:num_cases] for task in task_set
    }
    # Image and feature lists are positionally aligned after sorting.
    data_dicts_labled = [
        {
            "image": image_name,
            **{
                f"label_{task[:4]}": train_labels_labled[task][i]
                for task in task_set
            },
        }
        for i, image_name in enumerate(train_images_labled)
    ]
    train_files, val_files = get_fold(data_dicts_labled, fold_idx, n_splits, seed)

    train_images_unlabled = [
        case for case in train_images_all if case not in train_images_labled
    ]
    train_labels_unlabled = {
        task: [
            f for f in train_labels_all[task] if f not in train_labels_labled[task]
        ]
        for task in task_set
    }
    data_dicts_unlabled = [
        {
            "image": image_name,
            **{
                f"label_{task[:4]}": train_labels_unlabled[task][i]
                for task in task_set
            },
        }
        for i, image_name in enumerate(train_images_unlabled)
    ]

    train_files = train_files + data_dicts_unlabled
    print(
        f"\n Student {client_stu} for fold-{fold_idx} includes "
        f"{len(train_files)} training cases and {len(val_files)} validation cases! \n"
    )

    return train_files, val_files


def split_train_validation_stu_fold_5thclient(
    dataset_dir,
    client_stu,
    num_cases,
    n_case_stu,
    task_set,
    fold_idx=0,
    n_splits=5,
    seed=42,
):
    """Split the fifth-client workflow after combining all student cases."""
    data_dir_client = os.path.join(dataset_dir, client_stu)

    train_images_all = sorted(
        glob.glob(os.path.join(data_dir_client, "imagesTr", "*.nii.gz"))
    )[:n_case_stu]
    train_labels_all = {
        task: sorted(
            glob.glob(
                os.path.join(data_dir_client, f"{task}_features_Tr", "*.pt")
            )
        )
        for task in task_set
    }

    train_images_labled = sorted(
        glob.glob(os.path.join(data_dir_client, "imagesTr", "*.nii.gz"))
    )[:num_cases]
    train_labels_labled = {
        task: train_labels_all[task][:num_cases] for task in task_set
    }
    # Image and feature lists are positionally aligned after sorting.
    data_dicts_labled = [
        {
            "image": image_name,
            **{
                f"label_{task[:4]}": train_labels_labled[task][i]
                for task in task_set
            },
        }
        for i, image_name in enumerate(train_images_labled)
    ]

    train_images_unlabled = [
        case for case in train_images_all if case not in train_images_labled
    ]
    train_labels_unlabled = {
        task: [
            f for f in train_labels_all[task] if f not in train_labels_labled[task]
        ]
        for task in task_set
    }
    data_dicts_unlabled = [
        {
            "image": image_name,
            **{
                f"label_{task[:4]}": train_labels_unlabled[task][i]
                for task in task_set
            },
        }
        for i, image_name in enumerate(train_images_unlabled)
    ]

    all_dicts = data_dicts_labled + data_dicts_unlabled
    train_files, val_files = get_fold(all_dicts, fold_idx, n_splits, seed)
    print(
        f"\n Student {client_stu} for fold-{fold_idx} includes "
        f"{len(train_files)} training cases and {len(val_files)} validation cases! \n"
    )

    return train_files, val_files


def make_image_grid(data_dict):
    """Create a side-by-side image/label grid at each case's fullest label slice."""
    colList = []
    b, c, h, w, _ = data_dict["label"].shape
    assert c == 1, "Expected single-channel input with shape (b, 1, 224, 224, 128)"
    output_image = np.zeros((b, h, w))
    output_label = np.zeros((b, h, w))
    for i in range(b):
        curr_case = data_dict["label"][i, 0]
        # Select the depth slice containing the most labeled pixels.
        nonzero_counts = (curr_case != 0).sum(dim=(0, 1))
        max_z = nonzero_counts.argmax().item()
        output_label[i] = curr_case[:, :, max_z].cpu().numpy()
        output_image[i] = data_dict["image"][i, 0][:, :, max_z].cpu().numpy()

    output_label = np.swapaxes(output_label, 1, 2)
    output_image = np.swapaxes(output_image, 1, 2)
    colList = [np.concatenate(output_image), np.concatenate(output_label)]

    return np.expand_dims(np.concatenate(colList, axis=1), axis=0)


def make_image_grid_from_data_loader(data_loader):
    """Create an image grid from the first batch yielded by a data loader."""
    data_dict = next(iter(data_loader))
    return make_image_grid(data_dict)


def studens_dice_validation_check(
    dataset_dir,
    teacher_client_set,
    n_labeled_data,
    fold,
    split_num,
    teacher_data_transforms_val,
    val_batch_size,
    post_pred,
    post_label,
    device,
    model_stu,
    dice_metric,
    amp,
    Enable_tea,
    student_state_dirs,
):
    """Evaluate each saved student model on its aligned teacher-client task."""
    task_validation_student_metric = []
    idx = 0
    for client, n_case_tea in zip(teacher_client_set, n_labeled_data):
        data_dir_teacher = os.path.join(dataset_dir, client)
        val_images = sorted(
            glob.glob(os.path.join(data_dir_teacher, "imagesTr", "*.nii.gz"))
        )[:n_case_tea]
        val_labels = sorted(
            glob.glob(os.path.join(data_dir_teacher, "labelsTr", "*.nii.gz"))
        )[:n_case_tea]
        # Sorting is the existing contract for positionally pairing images and labels.
        val_data_dicts = [
            {"image": image_name, "label": label_name}
            for image_name, label_name in zip(val_images, val_labels)
        ]
        _, val_files = get_fold(val_data_dicts, fold, split_num, 42)

        val_ds = Dataset(data=val_files, transform=teacher_data_transforms_val)
        val_loader = DataLoader(
            val_ds, batch_size=val_batch_size, shuffle=True, num_workers=4
        )

        dict_load = torch.load(student_state_dirs[idx], weights_only=False)
        model_stu.load_state_dict(dict_load["model_state_dict"])
        model_stu.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs, val_labels = (
                    val_data["image"].to(device),
                    val_data["label"].to(device),
                )
                if amp:
                    with torch.amp.autocast("cuda", enabled=Enable_tea):
                        val_outputs = model_stu(val_inputs)[idx]
                else:
                    val_outputs = model_stu(val_inputs)[idx]
                val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                val_labels = [post_label(i) for i in decollate_batch(val_labels)]
                dice_metric(y_pred=val_outputs, y=val_labels)

            metric = dice_metric.aggregate()[0].item()
            dice_metric.reset()
        idx += 1
        task_validation_student_metric.append(metric)
    print(f"\n Student validation dice values are: {task_validation_student_metric} \n")

    return task_validation_student_metric
