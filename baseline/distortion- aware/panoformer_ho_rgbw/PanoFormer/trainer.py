from __future__ import absolute_import, division, print_function

import csv
import os
import numpy as np
import time
import json
import tqdm
import sys
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)
import torch
import torch.optim as optim
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = getattr(Image, "Resampling", Image).LANCZOS
from tensorboardX import SummaryWriter

torch.manual_seed(100)
torch.cuda.manual_seed(100)
from metrics import compute_depth_metrics, Evaluator
from metrics2 import AverageMeter, Result
from losses import BerhuLoss
import loss_gradient as loss_g
from network.binetwork.transmodel21 import Panoformer as transmodel2
import math


from PanoFormer.dataloads.holi_dataloader import HOLIDataset
import utils
import cv2


def gradient(x):
    gradient_model = loss_g.Gradient_Net()
    g_x, g_y = gradient_model(x)
    return g_x, g_y


def create_data_loaders(args):
    # Data loading code
    print("=> creating data loaders ...")
    if args.data != 'holicity':
        raise ValueError("Only Holicity is kept in this cleaned project.")

    rgb_path = '/workspace/datasets/holicity/pan512'
    gt_path = '/workspace/datasets/holicity/panorama-depth'

    train_rgb_dir = os.path.join(rgb_path, 'train')
    train_depth_dir = os.path.join(gt_path, 'train')

    val_rgb_dir = os.path.join(rgb_path, 'val')
    val_depth_dir = os.path.join(gt_path, 'val')
    sparsifier = None
    train_dataset = HOLIDataset(train_rgb_dir, train_depth_dir, type='train', modality='rgbd',
                                sparsifier=sparsifier)
    val_dataset = HOLIDataset(val_rgb_dir, val_depth_dir, type='val', modality='rgbd', sparsifier=sparsifier)

    return train_dataset, val_dataset


def create_weight():
      path = '/workspace/datasets/holicity/pan512/train/2008-07/8heFyix0weuW7Kzd6A_BLg.jpg'
      equi_inputs = cv2.imread(path)
      # print(torch.cuda.is_available())
      # TODO:生成权重图
      h, w, _ = equi_inputs.shape
      late = np.pi / 2
      tensor = torch.zeros(h, w)
      # tensor = tensor.cuda()
      tensor1 = torch.zeros(h, w)
      tensor1 = tensor1.cuda()
      for row in range(h):
          for j in range(w):
              per = np.pi / h
              lat = late - (np.pi / h) * row
              weight = np.cos(lat)
              tensor[row, j] = weight
              tensor1[row, j] = 1 - weight
      tensor = tensor.cuda()
      tensor1 = tensor1.cuda()
      tensor = torch.unsqueeze(tensor, 0)
      tensor = torch.unsqueeze(tensor, 0)

      return tensor


class Trainer:
    def __init__(self, settings):

        self.settings = settings
        self.device = torch.device("cuda" if len(self.settings.gpu_devices) else "cpu")
        self.gpu_devices = ','.join([str(id) for id in settings.gpu_devices])
        os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_devices

        self.log_path = os.path.join(self.settings.log_dir, self.settings.model_name)

        train_dataset, val_dataset = create_data_loaders(settings)  # TODO：改
        self.weight = create_weight()
        self.train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.settings.batch_size,
            shuffle=True, num_workers=12, prefetch_factor=2,
            drop_last=True,
            pin_memory=True, sampler=None
        )

        self.val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.settings.batch_size, num_workers=12,
                                                      prefetch_factor=2,
                                                      shuffle=False, pin_memory=True,
                                                      drop_last=True)


        num_train_samples = len(train_dataset)
        # self.num_total_steps = num_train_samples // self.settings.batch_size * self.settings.num_epochs

        # self.model = model()
        self.model = transmodel2()


        self.model.to(self.device)#TODO:改训练卡
        # self.model = torch.nn.DataParallel(self.model).cuda()  # for multi-gpu training

        self.parameters_to_train = list(self.model.parameters())

        self.optimizer = optim.Adam(self.parameters_to_train, self.settings.learning_rate)

        # TODO:与训练模型
        # if self.settings.load_weights_dir is not None:
        #     self.load_model()

        print("Training model named:\n ", self.settings.model_name)
        print("Models and tensorboard events files are saved to:\n", self.settings.log_dir)
        print("Training is using:\n ", self.device)

        self.compute_loss = BerhuLoss()
        self.evaluator = Evaluator()

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        self.save_settings()

        self.fieldnames = ['mae', 'mre', 'rmse',
                           'delta1', 'delta2', 'delta3'
                           ]
        self.output_directory = utils.get_output_directory(self.settings)
        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)
        self.train_csv = os.path.join(self.output_directory, 'train.csv')
        self.test_csv = os.path.join(self.output_directory, 'test.csv')
        self.test2_csv = os.path.join(self.output_directory, 'test2.csv')
        self.best_txt = os.path.join(self.output_directory, 'best.txt')
        resume = ''
        # create new csv files with only header
        if not resume:
            with open(self.train_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()
            with open(self.test_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()
            with open(self.test2_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()

    def train(self):
        """Run the entire training pipeline
        """
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        # self.validate()
        for self.epoch in range(self.settings.epochs):
            self.train_one_epoch()
            self.validate()
            if (self.epoch + 1) % self.settings.save_frequency == 0:
                # self.save_model()
                utils.save_checkpoint({
                    'args': self.settings,
                    'epoch': self.epoch,
                    'arch': self.settings.arch,
                    'model': self.model,
                    'optimizer': self.optimizer,
                }, self.epoch, self.output_directory, self.settings.save_frequency)  #

    def train_one_epoch(self):
        """Run a single epoch of training
        """
        self.model.train()

        pbar = tqdm.tqdm(self.train_loader)
        pbar.set_description("Training Epoch_{}".format(self.epoch))

        # print("=====================")
        for batch_idx, inputs in enumerate(pbar):

            outputs, losses = self.process_batch(inputs)
            self.optimizer.zero_grad()
            losses["loss"].backward()
            self.optimizer.step()

            # log less frequently after the first 1000 steps to save time & disk space
            early_phase = batch_idx % self.settings.log_frequency == 0 and self.step < 1000
            late_phase = self.step % 1000 == 0
            if early_phase or late_phase:
                # pred_depth = outputs["pred_depth"].detach()
                # gt_depth = inputs["gt_depth"]
                mask = inputs["val_mask"]
                pred_depth = outputs.detach() * mask
                gt_depth = inputs["gt_depth"] * mask
                depth_errors = compute_depth_metrics(gt_depth, pred_depth, mask)
                for i, key in enumerate(self.evaluator.metrics.keys()):
                    losses[key] = np.array(depth_errors[i].cpu())

                self.log("train", inputs, outputs, losses)

                write_to_file = True
                if write_to_file:
                    # print(1111111111111111111111111111)
                    with open(self.train_csv, 'a') as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                        writer.writerow({'mae': losses["err/mae"],
                                         'mre': losses["err/mre"],
                                         'rmse': losses["err/rms"],
                                         'delta1': losses["acc/a1"],
                                         'delta2': losses["acc/a2"],
                                         'delta3': losses["acc/a3"]})

            self.step += 1

    def process_batch(self, inputs):
        for key, ipt in inputs.items():
            # if key not in ["rgb"]:
            inputs[key] = ipt.to(self.device)

        losses = {}
        equi_inputs = inputs["normalized_rgb"]  # * inputs["val_mask"]
        tensor = self.weight
        if self.settings.arch == 'transmodel2':
            # if self.model.training:
            for i in range(int(math.log(self.settings.batch_size, 2))):
                    tensor = torch.cat((tensor, tensor), 0)
            outputs = self.model(equi_inputs, tensor)
        else:
            outputs = self.model(equi_inputs, tensor)
        # if self.model.training:
        # tensor = torch.cat((  tensor,  tensor), 0)
        # tensor = tensor.cuda()
        # weight = tensor
        # outputs = self.model(equi_inputs)

        gt = inputs["gt_depth"] * inputs["val_mask"]
        pred = outputs * inputs["val_mask"]
        outputs = outputs * inputs["val_mask"]

        G_x, G_y = gradient(gt.float())
        p_x, p_y = gradient(pred)
        losses["loss"] = self.compute_loss(inputs["gt_depth"].float
                                           () * inputs["val_mask"], outputs) + \
                         self.compute_loss(G_x, p_x) + \
                         self.compute_loss(G_y, p_y)

        # outputs["pred_depth"] = pred[inputs["val_mask"]]

        return outputs, losses

    def validate(self):
        """Validate the model on the validation set
        """
        self.model.eval()

        self.evaluator.reset_eval_metrics()

        average_meter = AverageMeter()
        pbar = tqdm.tqdm(self.val_loader)
        pbar.set_description("Validating Epoch_{}".format(self.epoch))

        with torch.no_grad():
            for batch_idx, inputs in enumerate(pbar):
                outputs, losses = self.process_batch(inputs)
                pred_depth = outputs.detach() * inputs["val_mask"]
                gt_depth = inputs["gt_depth"] * inputs["val_mask"]
                #me2
                self.result = Result()
                self.result.evaluate(pred_depth, gt_depth)
                average_meter.update(self.result, 1, 0, 256)
                #me1
                self.evaluator.compute_eval_metrics(gt_depth, pred_depth)

                skip = 1
                if batch_idx == 0:
                    img_merge = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], pred_depth)
                elif (batch_idx < 8 * skip) and (batch_idx % skip == 0):
                    row = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], pred_depth)
                    img_merge = utils.add_row(img_merge, row)
                elif batch_idx == 8 * skip:
                    filename = self.output_directory + '/comparisons_' + str(batch_idx) + '.png'
                    utils.save_image(img_merge, filename)
            self.avg = average_meter.average()
        self.evaluator.print()
        for i, key in enumerate(self.evaluator.metrics.keys()):
            losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())
        self.log("val", inputs, outputs, losses)

        write_to_file = True
        if write_to_file:
            with open(self.test_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writerow({'mae': losses["err/mae"],
                                 'mre': losses["err/mre"],
                                 'rmse': losses["err/rms"],
                                 'delta1': losses["acc/a1"],
                                 'delta2': losses["acc/a2"],
                                 'delta3': losses["acc/a3"]})
            with open(self.test2_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writerow({'mae': self.avg.mae,
                                 'mre': self.avg.mre,
                                 'rmse': self.avg.rmse,
                                 'delta1': self.avg.delta1,
                                 'delta2': self.avg.delta2,
                                 'delta3': self.avg.delta3

                                 })
        del inputs, outputs, losses

    def log(self, mode, inputs, outputs, losses):
        """Write an event to the tensorboard events file
        """
        outputs = outputs * inputs["val_mask"]
        inputs["gt_depth"] = inputs["gt_depth"] * inputs["val_mask"]
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar("{}".format(l), v, self.step)

        for j in range(min(4, self.settings.batch_size)):  # write a maxmimum of four images
            a = inputs["rgb"][j].data
            writer.add_image("rgb/{}".format(j), inputs["rgb"][j].data, self.step)
            # writer.add_image("cube_rgb/{}".format(j), inputs["cube_rgb"][j].data, self.step)
            writer.add_image("gt_depth/{}".format(j),
                             inputs["gt_depth"][j].data / inputs["gt_depth"][j].data.max(), self.step)
            writer.add_image("pred_depth/{}".format(j),
                             outputs[j].data / outputs[j].data.max(), self.step)

    def save_settings(self):
        """Save settings to disk so we know what we ran this experiment with
        """
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.settings.__dict__.copy()

        with open(os.path.join(models_dir, 'settings.json'), 'w') as f:
            json.dump(to_save, f, indent=2)

    def save_model(self):
        """Save model weights to disk
        """
        save_folder = os.path.join(self.output_directory, "models", "weights_{}".format(self.epoch))
        # save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        save_path = os.path.join(save_folder, "{}.pth".format("model"))
        to_save = self.model.state_dict()
        torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.optimizer.state_dict(), save_path)

    def load_model(self):
        """Load model from disk
        """
        self.settings.load_weights_dir = os.path.expanduser(self.settings.load_weights_dir)

        assert os.path.isdir(self.settings.load_weights_dir), \
            "Cannot find folder {}".format(self.settings.load_weights_dir)
        print("loading model from folder {}".format(self.settings.load_weights_dir))

        path = os.path.join(self.settings.load_weights_dir, "{}.pth".format("model"))
        model_dict = self.model.state_dict()
        pretrained_dict = torch.load(path)
        pretrained_dict.pop('input_proj.proj.0.weight')  # gai
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict, strict=False)

        # loading adam state
        optimizer_load_path = os.path.join(self.settings.load_weights_dir, "adam.pth")
        if os.path.isfile(optimizer_load_path):
            print("Loading Adam weights")
            optimizer_dict = torch.load(optimizer_load_path)
            # self.optimizer.load_state_dict(optimizer_dict)
            # optimizer_dict['state'].pop(0)
        else:
            print("Cannot find Adam weights so Adam is randomly initialized")
